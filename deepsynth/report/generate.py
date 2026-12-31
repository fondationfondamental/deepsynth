"""
Publication-quality univariate distribution comparison plots (original vs synthetic),
plus a standalone HTML report covering:
  1. every shared variable's univariate distribution (original vs synthetic), and
  2. pairwise correlation structure (original vs synthetic correlation matrices,
     with automatic scatter plots (real vs synthetic) for pairs whose correlation
     falls on the chosen side of a threshold).

Original/synthetic overlay plots (KDE for numeric columns, side-by-side bars for
categorical columns), rendered with matplotlib so you have full control over
colors, fonts, and layout for a figure in an academic paper.

Command line (this is what the pipeline stage `report_synthetic` runs):
    python -m deepsynth.report.generate \
        --real <run folder>/processed/dataset.csv \
        --synthetic <run folder>/diffusion/synthetic_data_full.csv \
        --output <run folder>/diffusion/report.html \
        --patient_id_name <name of the patient id column> \
        --corr_threshold 0.2 --threshold_mode above --corr_method pearson --max_pairs 40 \
        --accuracy_bins 10 --accuracy_max_pairs 10000 --accuracy_max_triples 2000 \
        --discriminator_folds 5 --match_decimals 3 --seed 42
Any failure stops the script: no column or section is skipped silently.

Usage (single figure, unchanged from before):
    from generate_distribution_report import plot_univariate_comparison

    fig, axes = plot_univariate_comparison(
        trn=train_df,
        syn=syn_df,
        columns=["age", "bmi", "diagnosis_code", "sex"],
        colors={"original": "#4C4C4C", "synthetic": "#3366CC"},
        ncols=2,
        save_path="fig_univariate_comparison.pdf",
    )

Usage (new HTML report, all shared variables + correlation evaluation):
    from generate_distribution_report import generate_html_report

    generate_html_report(
        df_real=trn,
        df_synth=syn,
        output_path="synthetic_data_report.html",
        corr_threshold=0.5,      # pairs matching threshold_mode get a scatter plot
        threshold_mode="below",  # "below" -> |corr| < threshold, "above" -> |corr| >= threshold
    )
"""

from __future__ import annotations

import base64
import html
import io
import json
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D
from scipy.spatial.distance import jensenshannon
from scipy.stats import gaussian_kde, wasserstein_distance
from matplotlib.colors import LinearSegmentedColormap

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.optimize import linear_sum_assignment

from deepsynth.report.global_scores import compute_global_scores  # noqa: E402
from deepsynth.config import Config
from deepsynth.experiment import Experiment, run_from_command_line
from deepsynth.preprocessing.column_rules import OBSERVED_SUFFIX
from deepsynth.preprocessing.infer_data_types import MAX_ORD_LEVELS
from deepsynth.report.derived_totals import DerivedTotals, compare_total, load_derived_totals


def _is_numeric_column(series: pd.Series, coercion_threshold: float = 0.98, min_unique: int = 8) -> bool:
    """
    Treats a column as numeric only if BOTH:
      1. its values are numeric — already-numeric dtype, or object/string values
         that coerce cleanly to numeric (>= coercion_threshold fraction), and
      2. it has at least `min_unique` distinct non-null values.

    Condition 2 matters for processed datasets where categorical variables
    (sex, diagnosis, Likert items, etc.) are stored as small-integer codes:
    without a cardinality check those would be treated as continuous and
    plotted/correlated as if they were, which is misleading. Lower `min_unique`
    if you have a genuinely continuous variable that happens to take few
    distinct values in this sample; raise it if some categorical codes still
    slip through with >= min_unique categories.
    """
    if isinstance(series.dtype, pd.CategoricalDtype) or pd.api.types.is_bool_dtype(series):
        return False

    if pd.api.types.is_numeric_dtype(series):
        coerced = series
    elif pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
        non_null = series.dropna()
        if non_null.empty:
            return False
        coerced = pd.to_numeric(non_null, errors="coerce")
        if coerced.notna().mean() < coercion_threshold:
            return False
    else:
        return False

    return pd.to_numeric(coerced, errors="coerce").dropna().nunique() >= min_unique


def _is_numeric(series: pd.Series, min_unique: int = 8) -> bool:
    """Thin alias over `_is_numeric_column` used by the univariate-plot dispatch."""
    return _is_numeric_column(series, min_unique=min_unique)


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


def _categorical_labels(series: pd.Series) -> pd.Series:
    """
    Converts a series to category-label strings for bar-plotting. If the values
    are numeric — or numeric-looking strings — they're rounded to the nearest
    integer first.

    This matters for low-cardinality integer-coded variables (e.g. a 0/1/2
    diagnosis code) when compared against synthetic output from a
    diffusion/VAE model: that model rarely emits the exact code, more often
    something like 0.87 or 1.34. Without rounding, every synthetic value
    becomes its own near-unique string label that essentially never matches
    a real category, so the synthetic bars all collapse to ~zero height and
    only the original (grey) bars are visible. Rounding first snaps each
    synthetic draw back onto its intended category.
    """
    numeric_like = pd.api.types.is_numeric_dtype(series)
    coerced = series
    if not numeric_like and (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
        coerced = pd.to_numeric(series, errors="coerce")
        non_null = coerced.dropna()
        numeric_like = len(non_null) > 0 and (coerced.notna().mean() >= 0.98)

    if numeric_like:
        rounded = pd.to_numeric(coerced, errors="coerce").round()
        return rounded.map(lambda v: "NaN" if pd.isna(v) else str(int(v)))

    return series.astype(str)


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
    min_unique_numeric: int = 8,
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
    min_unique_numeric: a column needs at least this many distinct non-null
               values (in both trn and syn) to be treated as numeric rather
               than categorical — filters out small-integer-coded categoricals.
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

        if _is_numeric(trn[col], min_unique=min_unique_numeric) and _is_numeric(syn[col], min_unique=min_unique_numeric):
            _plot_numeric(ax, trn[col], syn[col], colors, fill_alpha)
        else:
            _plot_categorical(ax, _categorical_labels(trn[col]), _categorical_labels(syn[col]), colors, max_categories)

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


def get_common_numeric_vars(
    df_real: pd.DataFrame,
    df_synth: pd.DataFrame,
    exclude: list[str] | None = None,
    min_unique: int = 8,
) -> list[str]:
    """
    Auto-detects all columns that are numeric (by content, not just dtype) in
    BOTH df_real and df_synth, instead of relying on a fixed predictor list.
    Use this when you want "every available shared numeric variable" rather
    than a curated NUMERIC_PREDICTORS list.

    `min_unique`: a column needs at least this many distinct non-null values
    (checked independently in df_real and df_synth) to count as numeric —
    filters out small-integer-coded categoricals in processed datasets.
    """
    exclude = set(exclude or [])
    real_numeric = {c for c in df_real.columns if _is_numeric_column(df_real[c], min_unique=min_unique)}
    synth_numeric = {c for c in df_synth.columns if _is_numeric_column(df_synth[c], min_unique=min_unique)}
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


# ---------------------------------------------------------------------------
# Report: palette, per-variable distances, figures and HTML page
# ---------------------------------------------------------------------------

REAL_COLOR = "#0F766E"        # deep teal
SYNTH_COLOR = "#EA580C"       # orange
_INK = "#1F2937"
_MUTED = "#6B7280"
_GRID = "#E5E7EB"
_SCATTER_SEED = 0             # which patients are drawn in the scatter plots (display only)


def _fig_to_base64(fig, dpi: int = 130) -> str:
    """Render a matplotlib figure to a base64-encoded PNG string (for inline <img> embedding)."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def _style_axes(ax) -> None:
    """Light, minimal axes shared by every figure of the report."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_GRID)
    ax.tick_params(labelsize=7, colors=_MUTED, length=2)
    ax.grid(axis="y", color=_GRID, lw=0.6)
    ax.set_axisbelow(True)


def _describe_variable(col: str, ori: pd.Series, syn: pd.Series, min_unique_numeric: int,
                       kind: str | None = None) -> dict:
    """Kind, distance between the real and the synthetic distribution, and a short summary of both.

    Numeric variables: Wasserstein distance after dividing by the real standard deviation
    (0 = identical). Other variables: Jensen-Shannon divergence between the category shares (base 2, 0 to 1).
    `kind` ("numeric" or "categorical") is given when the type of the column is known; otherwise it is guessed
    from the number of distinct values (`min_unique_numeric`).
    """
    if kind is None:
        kind = "numeric" if (_is_numeric(ori, min_unique=min_unique_numeric)
                             and _is_numeric(syn, min_unique=min_unique_numeric)) else "categorical"
    if kind == "numeric":
        o = pd.to_numeric(ori, errors="coerce").dropna().astype(float)
        s = pd.to_numeric(syn, errors="coerce").dropna().astype(float)
        if len(o) < 2 or len(s) < 2:
            return dict(col=col, kind="numeric", distance=np.nan, real="n/a", synth="n/a")
        scale = o.std() if o.std() > 0 else 1.0
        return dict(
            col=col, kind="numeric",
            distance=float(wasserstein_distance(o / scale, s / scale)),
            real=f"{o.mean():.2f} ± {o.std():.2f}",
            synth=f"{s.mean():.2f} ± {s.std():.2f}",
        )
    o_pct = _categorical_labels(ori).value_counts(normalize=True, dropna=False)
    s_pct = _categorical_labels(syn).value_counts(normalize=True, dropna=False)
    if o_pct.empty or s_pct.empty:
        return dict(col=col, kind="categorical", distance=np.nan, real="n/a", synth="n/a")
    cats = o_pct.index.union(s_pct.index)
    p = o_pct.reindex(cats, fill_value=0.0).to_numpy()
    q = s_pct.reindex(cats, fill_value=0.0).to_numpy()
    top = o_pct.index[0]
    return dict(
        col=col, kind="categorical",
        distance=float(jensenshannon(p, q, base=2) ** 2),
        real=f"{top}: {o_pct.iloc[0]:.0%}",
        synth=f"{top}: {s_pct.get(top, 0.0):.0%}",
    )


def _distribution_figure(
    col: str, ori: pd.Series, syn: pd.Series, kind: str, colors: dict, hist_bins: int, max_categories: int,
    font_family: str,
) -> str:
    """One variable: histogram + cumulative curve (numeric) or dot plot of the category shares (other)."""
    plt.rcParams["font.family"] = font_family
    if kind == "numeric":
        o = pd.to_numeric(ori, errors="coerce").dropna().astype(float).to_numpy()
        s = pd.to_numeric(syn, errors="coerce").dropna().astype(float).to_numpy()
        fig, (ax, ax2) = plt.subplots(2, 1, figsize=(4.0, 3.5), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
        if len(o) < 2 or len(s) < 2:
            ax.text(0.5, 0.5, "insufficient data", ha="center", va="center", fontsize=8, transform=ax.transAxes)
            ax2.axis("off")
        else:
            lo, hi = min(o.min(), s.min()), max(o.max(), s.max())
            if lo == hi:
                lo, hi = lo - 0.5, hi + 0.5
            edges = np.linspace(lo, hi, hist_bins + 1)
            for values, color in ((o, colors["original"]), (s, colors["synthetic"])):
                counts, _ = np.histogram(values, bins=edges, density=True)
                ax.stairs(counts, edges, fill=True, color=color, alpha=0.22)
                ax.stairs(counts, edges, color=color, lw=1.3)
                xs = np.sort(values)
                ax2.plot(xs, np.arange(1, len(xs) + 1) / len(xs), color=color, lw=1.3)
            ax.set_yticks([])
            ax2.set_ylim(0, 1)
            ax2.set_yticks([0, 0.5, 1])
            ax2.set_ylabel("cumulative", fontsize=7, color=_MUTED)
            _style_axes(ax2)
        _style_axes(ax)
    else:
        lab_o, lab_s = _categorical_labels(ori), _categorical_labels(syn)
        o_pct = lab_o.value_counts(normalize=True, dropna=False)
        s_pct = lab_s.value_counts(normalize=True, dropna=False)
        cats = o_pct.sort_values(ascending=False).index[:max_categories]
        ov, sv = o_pct.reindex(cats, fill_value=0.0).to_numpy(), s_pct.reindex(cats, fill_value=0.0).to_numpy()
        x = np.arange(len(cats))
        fig, ax = plt.subplots(figsize=(4.0, 3.0))
        ax.vlines(x - 0.12, 0, ov, color=colors["original"], lw=1.2, alpha=0.5)
        ax.vlines(x + 0.12, 0, sv, color=colors["synthetic"], lw=1.2, alpha=0.5)
        ax.scatter(x - 0.12, ov, s=34, color=colors["original"], zorder=3)
        ax.scatter(x + 0.12, sv, s=34, color=colors["synthetic"], marker="D", zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels([str(c) for c in cats], rotation=45, ha="right", fontsize=7)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        _style_axes(ax)
    fig.tight_layout()
    return _fig_to_base64(fig)


def compute_correlation_matrices(
    df_real: pd.DataFrame,
    df_synth: pd.DataFrame,
    variables: list[str] | None = None,
    exclude: list[str] | None = None,
    method: str = "pearson",
    min_unique_numeric: int = 8,
    check_numeric: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """
    Computes the pairwise correlation matrix (pandas `.corr`, pairwise-complete)
    for `variables` independently on df_real and df_synth, restricted to columns
    that are numeric (by content and cardinality) in BOTH frames.

    If `variables` is None, auto-detects via get_common_numeric_vars. With `check_numeric=False` the given
    `variables` are used as they are (the caller knows their type).
    """
    if variables is None:
        common_vars = get_common_numeric_vars(df_real, df_synth, exclude=exclude, min_unique=min_unique_numeric)
    elif not check_numeric:
        missing = [v for v in variables if v not in df_real.columns or v not in df_synth.columns]
        if missing:
            raise ValueError(f"Columns not present in both frames: {missing}")
        common_vars = list(variables)
    else:
        common_vars = [
            v for v in variables
            if v in df_real.columns and v in df_synth.columns
            and _is_numeric_column(df_real[v], min_unique=min_unique_numeric)
            and _is_numeric_column(df_synth[v], min_unique=min_unique_numeric)
        ]

    if len(common_vars) < 2:
        raise ValueError(
            f"Only {len(common_vars)} common numeric variable(s) found — need at least 2 "
            "to build a correlation matrix."
        )

    real_num = df_real[common_vars].apply(pd.to_numeric, errors="coerce")
    synth_num = df_synth[common_vars].apply(pd.to_numeric, errors="coerce")

    corr_real = real_num.corr(method=method)
    corr_synth = synth_num.corr(method=method)
    return corr_real, corr_synth, common_vars


def _correlation_figure(corr_real: pd.DataFrame, corr_synth: pd.DataFrame, diff_cap: float, font_family: str) -> str:
    """Real, synthetic and |difference| correlation matrices side by side."""
    plt.rcParams["font.family"] = font_family
    variables = corr_real.columns.tolist()
    n = len(variables)
    tick_fontsize = 7 if n <= 30 else max(4, int(210 / n))
    diff = (corr_real - corr_synth).abs()

    fig, grid = plt.subplots(2, 2, figsize=(12, 11))
    grid[1][1].axis("off")
    axes = [grid[0][0], grid[0][1], grid[1][0]]
    panels = [
        (corr_real, "Real", "PRGn", -1, 1, "correlation"),
        (corr_synth, "Synthetic", "PRGn", -1, 1, "correlation"),
        (diff, "Absolute difference", "magma_r", 0, diff_cap, f"|difference| (capped at {diff_cap:g})"),
    ]
    for ax, (mat, title, cmap, vmin, vmax, label) in zip(axes, panels):
        im = ax.imshow(mat.values, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(variables, rotation=90, fontsize=tick_fontsize, color=_MUTED)
        ax.set_yticklabels(variables, fontsize=tick_fontsize, color=_MUTED)
        ax.set_title(title, fontsize=11, color=_INK, loc="left")
        for side in ax.spines.values():
            side.set_visible(False)
        cbar = fig.colorbar(im, ax=ax, shrink=0.7, pad=0.02)
        cbar.set_label(label, fontsize=8, color=_MUTED)
        cbar.ax.tick_params(labelsize=7)
    fig.tight_layout()
    return _fig_to_base64(fig, dpi=140)


def _pair_figure(
    df_real: pd.DataFrame, df_synth: pd.DataFrame, var_x: str, var_y: str, r: float, s: float,
    colors: dict, scatter_points: int, font_family: str,
) -> str:
    """Two scatter plots (real, synthetic) of a pair of variables on the same axes."""
    plt.rcParams["font.family"] = font_family
    rng = np.random.default_rng(_SCATTER_SEED)
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.1), sharex=True, sharey=True)
    for ax, df, key, label, corr in (
        (axes[0], df_real, "original", "Real", r),
        (axes[1], df_synth, "synthetic", "Synthetic", s),
    ):
        xy = df[[var_x, var_y]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(xy) > scatter_points:
            xy = xy.iloc[rng.choice(len(xy), scatter_points, replace=False)]
        ax.scatter(xy[var_x], xy[var_y], s=9, alpha=0.45, color=colors[key], edgecolors="none")
        ax.set_title(f"{label}   r = {corr:.2f}", fontsize=9, color=_INK, loc="left")
        ax.set_xlabel(var_x, fontsize=8, color=_MUTED)
        _style_axes(ax)
    axes[0].set_ylabel(var_y, fontsize=8, color=_MUTED)
    fig.tight_layout()
    return _fig_to_base64(fig)


_CSS = """
:root { --ink:#1F2937; --muted:#6B7280; --line:#E5E7EB; --bg:#F8FAFC; --card:#FFFFFF;
        --real:#0F766E; --synth:#EA580C; --accent:#0F766E; }
* { box-sizing: border-box; }
body { margin:0; font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; color:var(--ink);
       background:var(--bg); display:grid; grid-template-columns: 220px 1fr; min-height:100vh; }
aside { position:sticky; top:0; height:100vh; padding:1.4rem 1.1rem; border-right:1px solid var(--line);
        background:var(--card); display:flex; flex-direction:column; gap:1.2rem; }
.brand { font-weight:700; font-size:1rem; line-height:1.3; }
nav a { display:block; padding:.45rem .6rem; border-radius:6px; color:var(--muted); text-decoration:none; font-size:.92rem; }
nav a:hover { background:var(--bg); color:var(--ink); }
.legend { margin-top:auto; font-size:.85rem; color:var(--muted); }
.legend div { margin:.25rem 0; }
.dot { display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:.5rem; }
.dia { display:inline-block; width:9px; height:9px; transform:rotate(45deg); margin-right:.55rem; }
main { padding:2rem 2.4rem 4rem; max-width:1500px; }
h1 { margin:0 0 .2rem; font-size:1.7rem; }
h2 { margin:2.6rem 0 .8rem; font-size:1.2rem; padding-bottom:.4rem; border-bottom:2px solid var(--accent); }
.sub { color:var(--muted); margin:0 0 1.4rem; }
.kpis { display:grid; grid-template-columns:repeat(auto-fit, minmax(170px, 1fr)); gap:.8rem; }
.kpi { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:.9rem 1rem; }
.kpi .v { font-size:1.55rem; font-weight:700; }
.kpi .l { color:var(--muted); font-size:.82rem; margin-top:.15rem; }
.controls { display:flex; flex-wrap:wrap; gap:.6rem; margin:.4rem 0 1rem; align-items:center; }
.controls input { padding:.45rem .7rem; border:1px solid var(--line); border-radius:6px; min-width:220px; font-size:.9rem; }
.controls button { padding:.42rem .8rem; border:1px solid var(--line); background:var(--card); border-radius:6px;
                   cursor:pointer; font-size:.88rem; color:var(--ink); }
.controls button.on { background:var(--accent); color:#fff; border-color:var(--accent); }
table { border-collapse:collapse; width:100%; background:var(--card); border:1px solid var(--line); border-radius:8px;
        overflow:hidden; font-size:.9rem; }
th, td { text-align:left; padding:.5rem .75rem; border-bottom:1px solid var(--line); }
th { background:var(--bg); color:var(--muted); font-weight:600; cursor:pointer; user-select:none; white-space:nowrap; }
td.num { font-variant-numeric: tabular-nums; }
.hint { color:var(--muted); font-size:.78rem; font-weight:400; margin-top:.1rem; }
table.scores { margin-bottom:1.2rem; }
h3 { font-size:1rem; margin:1.4rem 0 .5rem; }
.bar { display:inline-block; height:8px; border-radius:4px; background:var(--synth); vertical-align:middle; margin-right:.5rem; }
.tag { font-size:.75rem; padding:.1rem .45rem; border-radius:10px; background:var(--bg); color:var(--muted); }
.grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(330px, 1fr)); gap:1rem; }
.card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:.8rem; }
.card img { width:100%; height:auto; display:block; }
.card h3 { margin:0 0 .4rem; font-size:.95rem; }
.cap { color:var(--muted); font-size:.82rem; margin-top:.4rem; }
.wide { grid-column:1 / -1; }
.note { color:var(--muted); font-size:.9rem; }
@media (max-width: 860px) { body { grid-template-columns:1fr; } aside { position:static; height:auto; } main { padding:1.2rem; } }
"""

_JS = """
(function () {
  const cards = Array.from(document.querySelectorAll('#cards .card'));
  const rows = Array.from(document.querySelectorAll('#vartable tbody tr'));
  const q = document.getElementById('q');
  let kind = 'all';
  function apply() {
    const term = q.value.trim().toLowerCase();
    [cards, rows].forEach(function (items) {
      items.forEach(function (el) {
        const ok = (kind === 'all' || el.dataset.kind === kind) && el.dataset.name.indexOf(term) !== -1;
        el.style.display = ok ? '' : 'none';
      });
    });
  }
  q.addEventListener('input', apply);
  document.querySelectorAll('.controls button[data-kind]').forEach(function (b) {
    b.addEventListener('click', function () {
      kind = b.dataset.kind;
      document.querySelectorAll('.controls button[data-kind]').forEach(function (x) { x.classList.toggle('on', x === b); });
      apply();
    });
  });
  document.getElementById('bydist').addEventListener('click', function () {
    cards.sort(function (a, b) { return parseFloat(b.dataset.rel) - parseFloat(a.dataset.rel); });
    const holder = document.getElementById('cards');
    cards.forEach(function (c) { holder.appendChild(c); });
  });
  document.querySelectorAll('#vartable th').forEach(function (th, i) {
    let asc = false;
    th.addEventListener('click', function () {
      asc = !asc;
      const body = document.querySelector('#vartable tbody');
      rows.sort(function (a, b) {
        const x = a.children[i].dataset.v, y = b.children[i].dataset.v;
        const nx = parseFloat(x), ny = parseFloat(y);
        const cmp = (isNaN(nx) || isNaN(ny)) ? x.localeCompare(y) : nx - ny;
        return asc ? cmp : -cmp;
      });
      rows.forEach(function (r) { body.appendChild(r); });
    });
  });
})();
"""


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _number(x: float | int | None, fmt: str) -> str:
    """A score as text, "n/a" when the data has no value for it (e.g. no categorical column).

    Args:
        x (float | int | None): The score.
        fmt (str): Its format, e.g. ".3f".

    Returns:
        str: The formatted score.
    """
    return "n/a" if x is None else format(x, fmt)


def _evaluation_section_html(fidelity: dict, privacy: dict) -> str:
    """The 'Fidelity and privacy' section: the scores of the two evaluation steps, for this run.

    The numbers are the ones the evaluation steps saved (diffusion/fidelity_scores.json and
    diffusion/privacy_scores.json, see evaluate_fidelity and evaluate_privacy): they are exactly the
    numbers of those steps' logs, only rounded here.

    Args:
        fidelity (dict): The scores of evaluate_fidelity (see deepsynth.evaluation.fidelity.fidelity_table).
        privacy (dict): The scores of evaluate_privacy.

    Returns:
        str: The HTML of the section.
    """
    def row(label: str, hint: str, value: str) -> str:
        return f"<tr><td>{label}<div class='hint'>{hint}</div></td><td class='num'>{value}</td></tr>"

    fidelity_rows = "".join([
        row("Synthetic rows", f"real rows: {fidelity['real_rows']:,}", f"{fidelity['synthetic_rows']:,}"),
        row("Categorical JSD &darr;", "Jensen-Shannon divergence of the category shares, mean over the categorical "
            "and ordinal variables", _number(fidelity["categorical_jsd"], ".3f")),
        row("Continuous Wasserstein &darr;", "Wasserstein distance, mean over the continuous variables",
            _number(fidelity["continuous_wasserstein"], ".3f")),
        row("Correlation Frobenius (norm.) &darr;", "Frobenius norm of the difference of the association matrices, "
            "divided by the square root of their number of cells", _number(fidelity["correlation_frobenius_normalized"], ".3f")),
        row("MMD<sup>2</sup> (RBF) &darr;", "maximum mean discrepancy, unbiased, RBF kernel",
            _number(fidelity["mmd2_rbf"], ".4f")),
        row("Fréchet distance &darr;", f"on a PCA ({fidelity['fid_n_components']} components) of the encoded rows",
            _number(fidelity["frechet_distance"], ".3f")),
    ])
    privacy_rows = "".join([
        row("Exact-match rate (%) &darr;", "synthetic records equal to a reference record",
            _number(100 * privacy["exact_match_rate"], ".2f")),
        row("Records unusually close to real (%) &darr;", "synthetic records closer to the reference set than the "
            "5th-percentile held-out distance", _number(100 * privacy["close_to_real_share"], ".3f")),
        row("DCR synthetic&rarr;ref (median)", "distance to the closest reference record",
            _number(privacy["dcr_synthetic_median"], ".2f")),
        row("DCR holdout&rarr;ref (median, baseline)", "the same for the held-out real records",
            _number(privacy["dcr_holdout_median"], ".2f")),
        row("NNDR synthetic (median)", "closest / second-closest reference distance",
            _number(privacy["nndr_synthetic_median"], ".4f")),
        row("MIA-AUC (&rarr; 0.5)", "membership-inference attack, mean AUC", _number(privacy["attack_auc_mean"], ".4f")),
        row("Attacker advantage (&rarr; 0)", "2 &times; (AUC &minus; 0.5)", _number(privacy["attacker_advantage"], ".4f")),
    ])
    return f"""
  <section id="evaluation">
    <h2>Fidelity and privacy</h2>
    <h3>Fidelity of the synthetic data (lower is better for all distributional metrics, &darr;)</h3>
    <table class="scores"><thead><tr><th>Metric</th><th>This run</th></tr></thead><tbody>{fidelity_rows}</tbody></table>
    <h3>Privacy of the synthetic data</h3>
    <table class="scores"><thead><tr><th>Metric</th><th>This run</th></tr></thead><tbody>{privacy_rows}</tbody></table>
    <p class="note">Exact-match rate and the share of records unusually close to a real record should approach 0;
    membership-inference AUC should approach 0.5 and attacker advantage 0. The real data is split into a reference set
    ({privacy['reference_rows']:,} records) and a held-out set ({privacy['holdout_rows']:,} records); DCR is reported
    against the reference set for the synthetic data and for the held-out records (baseline): a synthetic DCR on par
    with or above the baseline indicates no memorisation. Computed by the steps evaluate_fidelity and evaluate_privacy;
    the exact values are in diffusion/fidelity_scores.json and diffusion/privacy_scores.json.</p>
  </section>
"""


def _stages_section_html(stage_scores: dict) -> str:
    """The 'Quality at each stage' section: the fidelity scores of the table of every stage.

    The numbers are the ones evaluate_stages saved (diffusion/stage_scores.json), only rounded here.

    Args:
        stage_scores (dict): The scores of evaluate_stages: real_rows, and stages (one dict per stage).

    Returns:
        str: The HTML of the section.
    """
    rows = "".join(
        f"<tr><td>{html.escape(s['stage'])}<div class='hint'>{html.escape(s['table'])}</div></td>"
        f"<td class='num'>{s['rows']:,}</td>"
        f"<td class='num'>{_number(s['categorical_jsd'], '.3f')}</td>"
        f"<td class='num'>{_number(s['continuous_wasserstein'], '.3f')}</td>"
        f"<td class='num'>{_number(s['correlation_frobenius_normalized'], '.3f')}</td>"
        f"<td class='num'>{_number(s['mmd2_rbf'], '.4f')}</td>"
        f"<td class='num'>{_number(s['frechet_distance'], '.3f')}</td></tr>"
        for s in stage_scores["stages"]
    )
    return f"""
  <section id="stages">
    <h2>Quality at each stage</h2>
    <table class="scores"><thead><tr><th>Stage</th><th>Rows</th><th>Categorical JSD &darr;</th>
    <th>Continuous Wasserstein &darr;</th><th>Correlation Frobenius (norm.) &darr;</th><th>MMD<sup>2</sup> (RBF) &darr;</th>
    <th>Fréchet distance &darr;</th></tr></thead><tbody>{rows}</tbody></table>
    <p class="note">The same scores as the fidelity table, for every table the pipeline decodes, compared with the
    {stage_scores['real_rows']:,} real records. The first four tables rebuild the real patients from their own latents;
    the last one holds the new, synthetic patients. A large gap between two rows points to the stage that loses the
    quality (between the last two rows: the diffusion). The tables are not all decoded the same way: the four checks take
    the most probable category, the final table draws it with the decoding settings of the config (sampling, temperature),
    and the check of the categorical VAE takes the most probable ordinal level where the other tables take the rounded
    expected level; compare the categorical scores of two rows with this in mind. The table of one VAE holds only that
    VAE's columns: n/a for the scores that need every column. Computed by the step evaluate_stages; the exact values are
    in diffusion/stage_scores.json.</p>
  </section>
"""


_ACTIVE, _DEAD = "#3366CC", "#B0B0B0"   # latent dimensions: active (report blue) / dead (gray)


def _latent_kl_figure(latent_scores: dict) -> str:
    """One panel per VAE: the KL of each latent dimension, largest first, with the dead threshold.

    Args:
        latent_scores (dict): The scores of evaluate_latents (one entry per VAE in "vaes").

    Returns:
        str: The figure as a base64 PNG.
    """
    vaes = latent_scores["vaes"]
    floor = 1e-4   # a KL of 0 cannot be drawn on a log scale: smaller values are drawn at this floor
    kls = [np.maximum([r["kl"] for r in v["rows"]], floor) for v in vaes]
    thresholds = [v["dead_dim_threshold"] for v in vaes]
    # one scale for both panels, from below the smallest KL and threshold to above the largest KL
    low = max(min(min(k.min() for k in kls), min(thresholds)) / 3, floor / 3)
    high = max(max(k.max() for k in kls), max(thresholds)) * 2

    fig, axes = plt.subplots(1, len(vaes), figsize=(6 * len(vaes), 3), sharey=True, squeeze=False)
    for ax, vae, kl, threshold in zip(axes[0], vaes, kls, thresholds):
        order = np.argsort(-kl, kind="stable")
        colors = [_DEAD if vae["rows"][i]["dead"] else _ACTIVE for i in order]
        ax.bar(np.arange(len(kl)), kl[order], width=1.0, color=colors, linewidth=0)
        ax.axhline(threshold, color=_MUTED, lw=1, ls="--")
        ax.text(len(kl), threshold, f"dead below KL = {threshold:g}", fontsize=7, color=_MUTED, ha="right",
                va="bottom", bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
        ax.set_yscale("log")
        ax.set_ylim(low, high)
        ax.set_xlim(-1, len(kl))
        ax.set_title(f"{vae['vae']} (run {vae['run']}): {vae['active_dims']} active, {vae['dead_dims']} dead",
                     fontsize=8, color=_MUTED, loc="left")
        ax.set_xlabel("latent dimensions, largest KL first", fontsize=7, color=_MUTED)
        _style_axes(ax)
    axes[0][0].set_ylabel("KL against N(0, 1)", fontsize=7, color=_MUTED)
    fig.legend(handles=[
        Line2D([0], [0], color=_ACTIVE, lw=6, label="active"),
        Line2D([0], [0], color=_DEAD, lw=6, label="dead"),
        Line2D([0], [0], color=_MUTED, lw=1, ls="--", label="dead threshold"),
    ], fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    return _fig_to_base64(fig)


def _latents_section_html(latent_scores: dict) -> str:
    """The 'Latent spaces of the VAEs' section: active and dead latent dimensions of each VAE.

    The numbers are the ones evaluate_latents saved (diffusion/latent_scores.json), only rounded here.

    Args:
        latent_scores (dict): The scores of evaluate_latents (one entry per VAE in "vaes").

    Returns:
        str: The HTML of the section.
    """
    rows = "".join(
        f"<tr><td>{html.escape(v['vae'])}<div class='hint'>run {v['run']}, {v['patients']:,} patients</div></td>"
        f"<td class='num'>{v['dimensions']}</td><td class='num'>{v['active_dims']}</td>"
        f"<td class='num'>{v['dead_dims']}</td><td class='num'>{v['dead_dim_threshold']:g}</td>"
        f"<td class='num'>{v['training_dead_dims']}</td><td class='num'>{v['mean_kl']:.3f}</td>"
        f"<td class='num'>{min(r['kl'] for r in v['rows']):.4f}</td></tr>"
        for v in latent_scores["vaes"]
    )
    return f"""
  <section id="latents">
    <h2>Latent spaces of the VAEs</h2>
    <table class="scores"><thead><tr><th>VAE</th><th>Dimensions</th><th>Active</th><th>Dead</th>
    <th>Dead if KL &lt;</th><th>Dead at training</th><th>Mean KL</th><th>Smallest KL</th></tr></thead>
    <tbody>{rows}</tbody></table>
    <div class="card wide"><img src="data:image/png;base64,{_latent_kl_figure(latent_scores)}" alt="KL of each latent dimension"></div>
    <p class="note">Each VAE compresses a patient into latent dimensions. For every patient the encoder gives a position
    (mean) and an uncertainty (spread) on each dimension. The KL of a dimension, averaged over the patients, says how far
    it is from the "empty" N(0, 1): a dimension whose KL is below the threshold puts every patient at the same place with
    full uncertainty, carries no information, and is dead (the decoder ignores it, and the diffusion learns noise there).
    The threshold is the one the VAE search grades the candidates with (vae.*_score.dead_dim_threshold). All the real
    patients are encoded again with the chosen run's checkpoint; "Dead at training" is the count the training recorded,
    on its validation part only. For the continuous VAE, the checkpoint holds the best epoch while the latents used by
    the fusion and the diffusion were made by the last epoch, and are random draws, not the means (see
    SCIENCE_NOTES.md §14 and §26). Computed by the step evaluate_latents; the exact values, per dimension, are in
    diffusion/latent_scores.json.</p>
  </section>
"""


_THIN = "#B91C1C"   # tail ratio below its bootstrap interval (thin tail)


def _tail_qq_figure(tail_scores: dict) -> str | None:
    """QQ plots of the worst variables: synthetic against real quantiles, p1 to p99, with the diagonal.

    Args:
        tail_scores (dict): The scores of evaluate_tails.

    Returns:
        str | None: The figure as a base64 PNG, None if no variable is shown.
    """
    names = tail_scores["worst"]["variables"]
    if not names:
        return None
    ncols = min(5, len(names))
    nrows = -(-len(names) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.4 * nrows), squeeze=False)
    for ax in axes.flat[len(names):]:
        ax.set_visible(False)
    for ax, name in zip(axes.flat, names):
        qq = tail_scores["worst"]["qq"][name]
        low, high = min(qq["real"] + qq["synthetic"]), max(qq["real"] + qq["synthetic"])
        ax.plot([low, high], [low, high], color=_MUTED, lw=0.8, ls="--")
        ax.scatter(qq["real"], qq["synthetic"], s=6, color=SYNTH_COLOR, linewidths=0)
        ax.set_title(name, fontsize=8, color=_INK, loc="left")
        _style_axes(ax)
    for ax in axes[-1]:
        ax.set_xlabel("real quantile", fontsize=7, color=_MUTED)
    for ax in axes[:, 0]:
        ax.set_ylabel("synthetic quantile", fontsize=7, color=_MUTED)
    fig.tight_layout()
    return _fig_to_base64(fig)


def _tail_ratio_figure(tail_scores: dict) -> str | None:
    """The tail mass ratio of every variable of the final table at the smallest level, with its interval.

    One panel per side; bars below their interval (thin tails) are drawn in red.

    Args:
        tail_scores (dict): The scores of evaluate_tails.

    Returns:
        str | None: The figure as a base64 PNG, None if no variable has a defined ratio.
    """
    level = f"{min(tail_scores['settings']['levels']):g}"
    variables = tail_scores["stages"][-1]["variables"]
    panels = []
    for side in ("upper", "lower"):
        entries = sorted(((v["tail_mass"][side][level], name) for name, v in variables.items()
                          if v["tail_mass"][side][level]["ratio"] is not None), key=lambda t: (t[0]["ratio"], t[1]))
        panels.append((side, entries))
    n = max(len(entries) for _, entries in panels)
    if n == 0:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11, max(2.5, 0.16 * n + 1)), squeeze=False)
    for ax, (side, entries) in zip(axes[0], panels):
        y = np.arange(len(entries))
        ratios = np.array([e["ratio"] for e, _ in entries])
        lows = np.array([e["ci"][0] for e, _ in entries])
        highs = np.array([e["ci"][1] for e, _ in entries])
        colors = [_THIN if r < lo else _ACTIVE for r, lo in zip(ratios, lows)]
        ax.barh(y, ratios, color=colors, height=0.7, linewidth=0)
        ax.scatter(ratios, y, s=12, color=colors, zorder=3)   # a ratio of 0 has no bar: the dot shows it
        ax.errorbar((lows + highs) / 2, y, xerr=(highs - lows) / 2, fmt="none", ecolor=_INK, elinewidth=0.8, capsize=2)
        ax.axvline(1, color=_MUTED, lw=1, ls="--")
        ax.set_yticks(y, [name for _, name in entries], fontsize=6)
        ax.set_ylim(-1, n)
        ax.set_title(f"{'Top' if side == 'upper' else 'Bottom'} {float(level) * 100:g}%: synthetic ÷ real "
                     "(red: cut tail)", fontsize=8, color=_MUTED, loc="left")
        ax.set_xlabel("1 = as real; black line: range that chance alone gives", fontsize=7, color=_MUTED)
        _style_axes(ax)
        ax.grid(axis="x", color=_GRID, lw=0.6)
    fig.tight_layout()
    return _fig_to_base64(fig)


def _cell(x: float | int | str | None, fmt: str) -> str:
    """One number of a tail table as a cell: "n/a" when undefined.

    Args:
        x (float | int | str | None): The value (text is shown as it is).
        fmt (str): The format of a number.

    Returns:
        str: The HTML cell.
    """
    if isinstance(x, str):
        return f"<td class='num'>{html.escape(x)}</td>"
    return f"<td class='num'>{'n/a' if x is None or pd.isna(x) else format(x, fmt)}</td>"


def _not_learned_section_html(not_learned: list[dict] | None) -> str:
    """The table "Columns not learned by the model" (preprocessing.column_rules keep_dominant).

    Args:
        not_learned (list[dict] | None): metadata.json "not_learned" (column, type, rule, observed, patients);
            None with drop_dominant: no section.

    Returns:
        str: The HTML section ("" if None).
    """
    if not_learned is None:
        return ""
    what = {"single_value": "written back with its single value", "too_few_observed": "left out (too few observed)"}
    rows = "".join(
        f"<tr><td>{html.escape(r['column'])}</td><td>{html.escape(r['type'])}</td>"
        f"<td>{html.escape(what.get(r['rule'], r['rule']))}</td>"
        f"<td class='num'>{r['observed']} of {r['patients']}</td></tr>" for r in not_learned)
    body = (f"""<table>
      <thead><tr><th>Column</th><th>Type</th><th>In the output</th><th>Observed patients</th></tr></thead>
      <tbody>{rows}</tbody>
    </table>""" if not_learned else "<p>Every column is learned by the model.</p>")
    return f"""<section id="not-learned">
    <h2>Columns not learned by the model</h2>
    <p>With <code>preprocessing.column_rules: keep_dominant</code>, a column with one single observed value is not
    trained: the output gets that value back (empty where a trained yes/no helper says the value is missing). A
    column with too few observed patients (<code>max_missing</code>, <code>min_observed</code>) is left out. None
    of these columns is in the scores of this report.</p>
    {body}
  </section>"""


def _few_levels_section_html(few_levels: list[dict] | None) -> str:
    """The table "Continuous columns with few distinct values" (build_dataset.few_level_continuous).

    Args:
        few_levels (list[dict] | None): metadata.json "few_level_continuous" (column, levels);
            None for an experiment made before this record existed: no section.

    Returns:
        str: The HTML section ("" if None).
    """
    if few_levels is None:
        return ""
    rows = "".join(f"<tr><td>{html.escape(r['column'])}</td><td class='num'>{r['levels']}</td></tr>"
                   for r in few_levels)
    body = (f"""<table>
      <thead><tr><th>Column</th><th>Distinct values</th></tr></thead>
      <tbody>{rows}</tbody>
    </table>""" if few_levels
            else f"<p>No continuous column has {MAX_ORD_LEVELS} or fewer distinct values.</p>")
    return f"""<section id="few-levels">
    <h2>Continuous columns with few distinct values</h2>
    <p>These columns are typed <code>continue</code> but have at most {MAX_ORD_LEVELS} distinct observed values: they
    are modelled as a smooth curve, so the synthetic data can hold values between the real levels. If a column is an
    item with a fixed set of answers, consider typing it <code>ord</code> in the types file. Nothing was changed
    automatically.</p>
    {body}
  </section>"""


def _derived_total_html(totals: DerivedTotals, total: str, figure: str) -> str:
    """One total of the section "Totals computed after generation": its plot and its three tables.

    Args:
        totals (DerivedTotals): The real and synthetic totals and items.
        total (str): The total.
        figure (str): Its distribution plot, base64 PNG.

    Returns:
        str: The HTML block.
    """
    metrics = compare_total(totals, total)
    real, syn = metrics["real"], metrics["synthetic"]
    stats = [("missing", "Missing share", ".1%"), ("mean", "Mean", ".3g"), ("sd", "Standard deviation", ".3g")] + [
        (k, f"Quantile {k[1:]}", ".3g") for k in real if k.startswith("q")]
    stat_rows = "".join(f"<tr><td>{label}</td>{_cell(real[k], fmt)}{_cell(syn[k], fmt)}</tr>"
                        for k, label, fmt in stats)
    extreme_rows = "".join(
        f"<tr><td>{e['side']} the real {e['percentile']}th percentile</td>{_cell(e['threshold'], '.3g')}"
        f"{_cell(e['real'], '.1%')}{_cell(e['synthetic'], '.1%')}</tr>" for e in metrics["extremes"])
    item_rows = "".join(
        f"<tr><td>{html.escape(i['item'])}</td>{_cell(i['real'], '.2f')}{_cell(i['synthetic'], '.2f')}"
        f"{_cell(i['difference'], '.2f')}</tr>" for i in metrics["items"])
    name = html.escape(total)
    return f"""<h3>{name}</h3>
    <div class="card wide"><img src="data:image/png;base64,{figure}" alt="{name}"></div>
    <table>
      <thead><tr><th>Distribution</th><th>Real</th><th>Synthetic</th></tr></thead>
      <tbody>{stat_rows}</tbody>
    </table>
    <table>
      <thead><tr><th>Patients</th><th>Threshold</th><th>Real</th><th>Synthetic</th></tr></thead>
      <tbody>{extreme_rows}</tbody>
    </table>
    <table>
      <thead><tr><th>Item</th><th>Spearman with the total, real</th><th>Synthetic</th><th>|Difference|</th></tr></thead>
      <tbody>{item_rows}</tbody>
    </table>"""


def _derived_totals_section_html(totals: DerivedTotals, colors: dict, hist_bins: int, max_categories: int,
                                 font_family: str) -> str:
    """The section "Totals computed after generation" (decoding.derived_columns, TEMPORARY).

    Args:
        totals (DerivedTotals): The real and synthetic totals and items (see deepsynth/report/derived_totals.py).
        colors (dict): "original" and "synthetic" colors.
        hist_bins (int): Bins of the histograms.
        max_categories (int): Passed to the distribution plot.
        font_family (str): Font of the plots.

    Returns:
        str: The HTML section.
    """
    blocks = "".join(
        _derived_total_html(totals, total, _distribution_figure(
            total, totals.real[total], totals.synthetic[total], "numeric", colors, hist_bins, max_categories,
            font_family))
        for total in totals.formulas)
    return f"""<section id="derived-totals">
    <h2>Totals computed after generation</h2>
    <p>These totals are not generated: each one is computed from its decoded items with the formula of
    <code>decoding.derived_columns</code> (missing if an item is missing). They are in no other section or score of
    this report: the metrics below are their own, in original units. The correlation of a total with each of its items
    shows whether the links between the items were kept: an extreme total needs several high items in the same
    patient.</p>
    {blocks}
  </section>"""


def _normal_scores_section_html(record: dict | None) -> str:
    """The 'Preprocessing' section: the normal score of each continuous column, and why.

    Args:
        record (dict | None): processed/normal_scores.json written by build_dataset ({"setting", "columns":
            column -> {method, share_at_bound_with_sklearn, reason}}); None for an experiment made before
            this record existed.

    Returns:
        str: The HTML section.
    """
    intro = """<p>Before any model sees the data, each continuous column is turned into scores on a bell curve
    (the median patient about 0, a patient above 98&nbsp;% of the others about +2). Two methods:</p>
    <ul>
      <li><b>sklearn_quantile</b> (scikit-learn): can put patients on the isolated score <b>-5.2 or +5.2</b>,
      where a bell curve has 1 patient in 10 million: the lowest level of columns whose lowest value is 0 or
      small (Likert items, sum scores), every patient of a constant column whose value is 0 or small, both levels of a 0/1 column. The
      models cannot reproduce such a spike.</li>
      <li><b>mid_rank</b>: tied patients get the score of their middle rank, next to the others (a 25&nbsp;%
      floor: -1.15). On an ordinary column the scores are almost the same as sklearn_quantile.</li>
    </ul>
    <p>The setting <code>preprocessing.normal_score</code> uses one of them for every column, or
    <b>auto</b>: each column is fitted with sklearn_quantile, and switched to mid_rank only if some of its
    patients land on -5.2 or +5.2.</p>"""
    if record is None:
        return f"""<section id="preprocessing">
    <h2>Preprocessing: normal score of each column</h2>
    {intro}
    <p class="note">Not recorded: this experiment was made before build_dataset saved
    processed/normal_scores.json. Every continuous column used sklearn_quantile.</p>
  </section>"""
    columns = record["columns"]
    mid = [c for c, r in columns.items() if r["method"] == "mid_rank"]
    hit = [c for c, r in columns.items() if r["share_at_bound_with_sklearn"] > 0]
    ordered = sorted(columns.items(), key=lambda kv: (kv[1]["method"] != "mid_rank",
                                                      -kv[1]["share_at_bound_with_sklearn"], kv[0]))
    rows = "".join(
        f"<tr><td>{html.escape(name)}</td><td>{html.escape(r['method'])}</td>"
        f"<td class='num'>{100 * r['share_at_bound_with_sklearn']:.1f}%</td><td>{html.escape(r['reason'])}</td></tr>"
        for name, r in ordered)
    return f"""<section id="preprocessing">
    <h2>Preprocessing: normal score of each column</h2>
    <ul>
      <li>Setting: <b>{html.escape(record["setting"])}</b>. {len(mid)} of {len(columns)} columns use mid_rank,
      {len(columns) - len(mid)} use sklearn_quantile.</li>
      <li>{len(hit)} of {len(columns)} columns would have patients on -5.2 or +5.2 with sklearn_quantile.</li>
    </ul>
    {intro}
    <table>
      <thead><tr><th>Column</th><th>Method used</th>
      <th title="share of the column's patients that sklearn_quantile puts on -5.2 or +5.2">% at ±5.2 with sklearn_quantile ⓘ</th>
      <th>Why</th></tr></thead>
      <tbody>{rows}</tbody>
    </table>
    <p class="note">Chosen by the step build_dataset; saved in processed/normal_scores.json.</p>
  </section>"""


def _tails_section_html(tail_scores: dict) -> str:
    """The 'Extreme values (tails)' section: per-stage table, worst variables, QQ plots, ratios, ordinal extremes.

    The numbers are the ones evaluate_tails saved (diffusion/tail_scores.json), only rounded here.

    Args:
        tail_scores (dict): The scores of evaluate_tails.

    Returns:
        str: The HTML of the section.
    """
    from deepsynth.evaluation.tails import findings, stage_columns, stage_table, worst_table   # as the step prints them

    columns = stage_columns(tail_scores)
    stages = stage_table(tail_scores)
    wrap = "style='white-space:normal; vertical-align:bottom; min-width:7.5rem'"   # long names: wrap, not one line
    head = "".join(f"<th {wrap}>{html.escape(name)}<div class='hint'>{html.escape(hint)}</div></th>"
                   for name, hint in columns.items())
    # Rows, the share within chance (in %) and the count of cut tails have no decimals (iterrows gives floats)
    whole = {name for i, name in enumerate(columns) if i == 0 or name.startswith(("Within chance", "Variables with"))}
    stage_rows = "".join(
        f"<tr><td>{html.escape(label)}<div class='hint'>{html.escape(s['table'])}</div></td>"
        + "".join(_cell(row[c], ",.0f" if c in whole else ".2f") for c in stages.columns)
        + "</tr>"
        for (label, row), s in zip(stages.iterrows(), tail_scores["stages"])
    )
    sentences = "".join(f"<li>{html.escape(sentence)}</li>" for sentence in findings(tail_scores))
    worst = worst_table(tail_scores)
    worst_head = "".join(f"<th {wrap}>{html.escape(c)}</th>" for c in worst.columns)
    worst_rows = "".join(
        f"<tr><td>{html.escape(name)}</td>" + "".join(_cell(row[c], "") for c in worst.columns) + "</tr>"
        for name, row in worst.iterrows()
    )
    qq = _tail_qq_figure(tail_scores)
    ratios = _tail_ratio_figure(tail_scores)
    qq_html = (f'<div class="card wide"><img src="data:image/png;base64,{qq}" alt="QQ plots of the worst variables"></div>'
               if qq else "")
    ratio_html = (f'<div class="card wide"><img src="data:image/png;base64,{ratios}" alt="tail mass ratios"></div>'
                  if ratios else "")

    o = tail_scores["ordinal"]
    outside = sorted(((v[e]["ratio"], name, e, v[e]["ci"]) for name, v in o["variables"].items() for e in ("lowest", "highest")
                      if v[e]["inside"] is False), key=lambda t: (t[0], t[1], t[2]))
    outside_rows = "".join(
        f"<tr><td>{html.escape(name)}</td><td>{e}</td><td class='num'>{r:.2f}</td>"
        f"<td class='num'>{ci[0]:.2f} to {ci[1]:.2f}</td></tr>" for r, name, e, ci in outside[:tail_scores["settings"]["worst_n"]]
    )
    ordinal_html = (
        f"<p>{o['columns']} ordinal columns (clinical scales) of the final table. How often the lowest and the highest "
        f"level of each scale appear, synthetic ÷ real (1 = as real): lowest level "
        f"{_number(o['mean_ratio']['lowest'], '.2f')}, highest level {_number(o['mean_ratio']['highest'], '.2f')} "
        f"(mean over the columns). Outside the chance range: {o['outside']['lowest']} columns for the lowest level, "
        f"{o['outside']['highest']} for the highest.</p>"
        + (f"<table class='scores'><thead><tr><th>Column</th><th>Level</th><th>Synthetic ÷ real</th>"
           f"<th>Chance range</th></tr></thead>"
           f"<tbody>{outside_rows}</tbody></table>" if outside_rows else "")
    ) if o["columns"] else "<p>No ordinal column.</p>"

    return f"""
  <section id="tails">
    <h2>Extreme values (tails)</h2>
    <p class="note">Are the very high and very low values of the real patients still there at each stage of the
    pipeline? Each row compares one table with the real data <strong>before</strong> the preprocessing clip
    ({tail_scores['real_rows']:,} patients), in original units. "Top 1%: synthetic ÷ real" counts the patients above the
    real 99th percentile, synthetic divided by real: 1 = as many as real, 0 = none. The line under each column name says
    how to read it; every metric is explained in docs/TAIL_METRICS.html.</p>
    <h3>What the numbers say</h3>
    <ul>{sentences}</ul>
    <table class="scores"><thead><tr><th {wrap}>Stage<div class='hint'>the table compared</div></th>{head}</tr></thead>
    <tbody>{stage_rows}</tbody></table>
    <h3>The {len(worst)} worst variables ({html.escape(tail_scores['worst']['stage'])})</h3>
    <table class="scores"><thead><tr><th>Variable</th>{worst_head}</tr></thead><tbody>{worst_rows}</tbody></table>
    <h3>QQ plots of these variables (real quantiles p1 to p99 only)</h3>
    <p class="note">On the diagonal: same distribution. Flattening at an end: the tail is cut.</p>
    {qq_html}
    <h3>Tail mass ratio of every variable (final table)</h3>
    {ratio_html}
    <h3>Ordinal extremes</h3>
    {ordinal_html}
    <p class="note">Computed by the step evaluate_tails; the exact values are in diffusion/tail_scores.json.</p>
  </section>
"""


def write_tail_page(tail_scores: dict, output_path: str, title: str) -> str:
    """Write the 'Extreme values (tails)' section as a page of its own (no other input needed).

    Args:
        tail_scores (dict): The scores of evaluate_tails.
        output_path (str): The HTML file to write.
        title (str): The title of the page.

    Returns:
        str: output_path.
    """
    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>{_CSS}</style>
</head>
<body>
<aside>
  <div class="brand">{html.escape(title)}</div>
  <nav><a href="#tails">Extreme values (tails)</a></nav>
</aside>
<main>
{_tails_section_html(tail_scores)}
</main>
</body>
</html>
"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(page)
    return output_path


def _scores_section_html(scores: dict, n_bins: int) -> str:
    """The 'Global scores' section: accuracy, similarity and distances, each next to its reference."""
    full, half_s, half_r = scores["full"], scores["half_synth"], scores["half_real"]
    dist, n = scores["distances"], scores["sizes"]

    def avg(s: dict) -> float:
        return (s["univariate"] + s["bivariate"] + s["trivariate"]) / 3

    def row3(label: str, hint: str, a: str, b: str, c: str) -> str:
        return (f"<tr><td>{label}<div class='hint'>{hint}</div></td><td class='num'>{a}</td>"
                f"<td class='num'>{b}</td><td class='num'>{c}</td></tr>")

    head3 = ("<thead><tr><th>Score</th><th>Synthetic vs real</th><th>Synthetic vs real, half samples</th>"
             "<th>Real vs real, half samples</th></tr></thead>")
    acc_rows = "".join([
        row3("Univariate", "each variable on its own", *(_pct(s["univariate"]) for s in (full, half_s, half_r))),
        row3("Bivariate", f"{n['pairs']:,} pairs of variables", *(_pct(s["bivariate"]) for s in (full, half_s, half_r))),
        row3("Trivariate", f"{n['triples']:,} random triples of variables",
             *(_pct(s["trivariate"]) for s in (full, half_s, half_r))),
        row3("<b>Average</b>", "of the three", *(f"<b>{_pct(avg(s))}</b>" for s in (full, half_s, half_r))),
    ])
    sim_rows = "".join([
        row3("Discriminator AUC", "0.5 = a classifier cannot tell the two tables apart, 1 = it always can; "
             "well below 0.5 = rows copied",
             *(f"{s['discriminator_auc']:.3f}" for s in (full, half_s, half_r))),
        row3("MMD", "0 = same distribution (RBF kernel, numeric encoding)", *(f"{s['mmd']:.4f}" for s in (full, half_s, half_r))),
        row3("Fréchet distance", "0 = same distribution (on a PCA of the encoded rows)",
             *(f"{s['frechet']:.2f}" for s in (full, half_s, half_r))),
    ])
    dist_rows = "".join([
        f"<tr><td>Identical rows<div class='hint'>share of rows that match another table's row exactly</div></td>"
        f"<td class='num'>{_pct(dist['identical_synth'])}</td><td class='num'>{_pct(dist['identical_real'])}</td></tr>",
        f"<tr><td>Distance to the closest record, median<div class='hint'>DCR, on the numeric encoding</div></td>"
        f"<td class='num'>{dist['dcr_median_synth']:.3f}</td><td class='num'>{dist['dcr_median_real']:.3f}</td></tr>",
        f"<tr><td>Distance to the closest record, 5th percentile<div class='hint'>the closest records</div></td>"
        f"<td class='num'>{dist['dcr_p5_synth']:.3f}</td><td class='num'>{dist['dcr_p5_real']:.3f}</td></tr>",
        f"<tr><td>Nearest-neighbour distance ratio, median<div class='hint'>closest / second closest; low = near one record</div></td>"
        f"<td class='num'>{dist['nndr_median_synth']:.3f}</td><td class='num'>{dist['nndr_median_real']:.3f}</td></tr>",
    ])
    return f"""
  <section id="scores">
    <h2>Global scores</h2>
    <h3>Accuracy: how close the binned distributions are (higher is better, 100% = identical)</h3>
    <table class="scores">{head3}<tbody>{acc_rows}</tbody></table>
    <h3>Similarity: can the two tables be told apart?</h3>
    <table class="scores">{head3}<tbody>{sim_rows}</tbody></table>
    <h3>Distances: are synthetic rows copies of real rows?</h3>
    <table class="scores">
      <thead><tr><th>Score</th><th>Synthetic &rarr; real</th><th>Real &rarr; other real</th></tr></thead>
      <tbody>{dist_rows}</tbody>
    </table>
    <p class="note">Accuracy is 100% minus the total variation distance between binned distributions: numeric variables
    in {n_bins} quantile bins of the real data, other variables by category; missing values form their own bin.
    Two samples of the same data never match perfectly, and smaller samples differ more by chance: compare the two
    half-sample columns ({n['half']:,} rows each) with each other, not with the full-sample column. No patient is held
    out of the training of the generative models, so the real data itself is the reference. For the distances, the
    synthetic rows should not be much closer to a real row than real rows are to each other; a much smaller distance, or
    many identical rows, would mean copying.</p>
  </section>
"""


def generate_html_report(
    df_real: pd.DataFrame,
    df_synth: pd.DataFrame,
    columns: list[str] | None = None,
    exclude: list[str] | None = None,
    colors: dict | None = None,
    corr_threshold: float = 0.2,
    threshold_mode: str = "above",
    corr_method: str = "pearson",
    max_pairs_plotted: int = 40,
    hist_bins: int = 30,
    max_categories: int = 10,
    scatter_points: int = 800,
    font_family: str = "sans-serif",
    output_path: str = "synthetic_data_report.html",
    title: str = "Synthetic data report",
    min_unique_numeric: int = 8,
    score_settings: dict | None = None,
    column_types: dict | None = None,
    evaluation_scores: dict | None = None,
    stage_scores: dict | None = None,
    latent_scores: dict | None = None,
    tail_scores: dict | None = None,
    normal_scores: dict | None = None,
    not_learned: list[dict] | None = None,
    few_levels: list[dict] | None = None,
    derived_totals: DerivedTotals | None = None,
) -> str:
    """
    Builds a self-contained HTML page (images inlined, a few lines of JavaScript for sorting and
    filtering, no external file) with:

      1. A summary: sizes, the median distance between the real and the synthetic distributions,
         and how well the correlations are preserved.
      2. A table of every variable, with one distance per variable: the Wasserstein distance on
         the real standard-deviation scale for numeric variables, the Jensen-Shannon divergence
         of the category shares for the others (0 = identical). Click a header to sort.
      3. One card per variable: histogram and cumulative curve (numeric) or dot plot of the
         category shares (others), real vs synthetic. Search, filter by type, or sort by distance.
      4. The correlation matrices (real, synthetic, absolute difference) over the numeric variables
         and the pairs whose correlation differs the most.
      5. A scatter plot of each pair whose discrepancy |corr_real - corr_synth| matches
         `threshold_mode` ("above" = relationship NOT preserved, "below" = preserved), worst first,
         at most `max_pairs_plotted`.

    `min_unique_numeric`: a column needs at least this many distinct non-null values (in both
    frames) to be treated as numeric; small-integer codes (sex, arm, ...) are treated as categories.

    `score_settings`: dict with n_bins, max_pairs, max_triples, folds, decimals and seed (see
    deepsynth/report/global_scores.py). If given, a "Global scores" section is added (accuracy, similarity,
    distances, each next to a real-vs-real reference); if None, that section is left out.

    `evaluation_scores`: dict with "fidelity" and "privacy", the scores saved by the evaluation steps. If
    given, a "Fidelity and privacy" section shows them; if None, that section is left out.

    `stage_scores`: the scores saved by evaluate_stages. If given, a "Quality at each stage" section shows
    them; if None, that section is left out.

    `latent_scores`: the scores saved by evaluate_latents. If given, a "Latent spaces of the VAEs" section
    shows them; if None, that section is left out.

    `tail_scores`: the scores saved by evaluate_tails. If given, an "Extreme values (tails)" section shows
    them; if None, that section is left out.

    `normal_scores`: processed/normal_scores.json of build_dataset (the normal score of each continuous
    column, and why). A "Preprocessing" section always shows it; if None (an experiment made before this
    record existed), the section says so.

    `not_learned`: the columns not trained (processed/metadata.json, preprocessing.column_rules keep_dominant).
    If given, a "Columns not learned by the model" table follows the Preprocessing section; if None, none.

    `few_levels`: the continuous columns with few distinct values (processed/metadata.json
    "few_level_continuous"). If given, a "Continuous columns with few distinct values" section follows; if None (an
    experiment made before this record existed), none.

    `derived_totals`: the totals computed after generation (decoding.derived_columns, TEMPORARY). If given, a
    "Totals computed after generation" section compares them with their own metrics; if None, none.

    Any failure stops the function: no variable or section is skipped silently.
    Returns the output_path written.
    """
    colors = colors or {"original": REAL_COLOR, "synthetic": SYNTH_COLOR}
    if threshold_mode not in ("below", "above"):
        raise ValueError("threshold_mode must be 'below' or 'above'")

    exclude = exclude or []
    if columns is None:
        columns = [c for c in df_real.columns if c in df_synth.columns and c not in exclude]
    else:
        missing = [c for c in columns if c not in df_real.columns or c not in df_synth.columns]
        if missing:
            raise ValueError(f"Columns not present in both frames: {missing}")
    if not columns:
        raise ValueError("No variable shared by the real and the synthetic data.")

    # ---- per-variable distance + figure
    if column_types is not None:
        untyped = [c for c in columns if column_types.get(c) not in ("continue", "ord", "cat")]
        if untyped:
            raise ValueError(f"column_types must give 'continue', 'ord' or 'cat' for every column; missing: {untyped}")
        kinds = {c: ("numeric" if column_types[c] == "continue" else "categorical") for c in columns}
    else:
        kinds = {c: None for c in columns}
    infos = [_describe_variable(c, df_real[c], df_synth[c], min_unique_numeric, kinds[c]) for c in columns]
    max_by_kind = {
        k: max([i["distance"] for i in infos if i["kind"] == k and not np.isnan(i["distance"])] or [0.0])
        for k in ("numeric", "categorical")
    }
    for i in infos:
        top = max_by_kind[i["kind"]]
        i["rel"] = 0.0 if (np.isnan(i["distance"]) or top == 0) else i["distance"] / top

    scores = None
    if score_settings is not None:
        # the scores need each column's type ("continue", "ord" or "cat"); without column_types,
        # the guessed kind of each column stands in (numeric -> continue, other -> cat)
        types = ({c: column_types[c] for c in columns} if column_types is not None
                 else {i["col"]: ("continue" if i["kind"] == "numeric" else "cat") for i in infos})
        scores = compute_global_scores(df_real[columns], df_synth[columns], types, **score_settings)

    card_html = []
    for i in infos:
        img = _distribution_figure(i["col"], df_real[i["col"]], df_synth[i["col"]], i["kind"], colors,
                                   hist_bins, max_categories, font_family)
        name = html.escape(i["col"])
        dist = "n/a" if np.isnan(i["distance"]) else f"{i['distance']:.3f}"
        card_html.append(
            f'<div class="card" id="v-{name}" data-kind="{i["kind"]}" data-name="{name.lower()}" data-rel="{i["rel"]:.4f}">'
            f'<h3>{name} <span class="tag">{i["kind"]}</span></h3>'
            f'<img src="data:image/png;base64,{img}" alt="{name}">'
            f'<div class="cap">distance {dist} &middot; real {html.escape(i["real"])} &middot; '
            f'synthetic {html.escape(i["synth"])}</div></div>'
        )

    table_rows = []
    for i in sorted(infos, key=lambda d: -d["rel"]):
        name = html.escape(i["col"])
        dist = "n/a" if np.isnan(i["distance"]) else f"{i['distance']:.3f}"
        metric = "Wasserstein (SD units)" if i["kind"] == "numeric" else "Jensen-Shannon"
        table_rows.append(
            f'<tr data-kind="{i["kind"]}" data-name="{name.lower()}">'
            f'<td data-v="{name.lower()}"><a href="#v-{name}">{name}</a></td>'
            f'<td data-v="{i["kind"]}"><span class="tag">{i["kind"]}</span></td>'
            f'<td class="num" data-v="{i["rel"]:.4f}"><span class="bar" style="width:{i["rel"] * 90:.0f}px"></span>{dist}</td>'
            f'<td data-v="{metric}">{metric}</td>'
            f'<td data-v="{html.escape(i["real"])}">{html.escape(i["real"])}</td>'
            f'<td data-v="{html.escape(i["synth"])}">{html.escape(i["synth"])}</td></tr>'
        )

    # ---- correlations
    if column_types is not None:      # continuous and ordinal columns; nominal categories have no order to correlate
        corr_candidates = [c for c in columns if column_types[c] in ("continue", "ord")]
    else:
        corr_candidates = columns
    corr_real, corr_synth, corr_vars = compute_correlation_matrices(
        df_real, df_synth, variables=corr_candidates, exclude=exclude, method=corr_method,
        min_unique_numeric=min_unique_numeric, check_numeric=column_types is None,
    )
    diff_matrix = (corr_real - corr_synth).abs()
    corr_img = _correlation_figure(corr_real, corr_synth, diff_cap=0.5, font_family=font_family)

    pairs = []
    for a, vx in enumerate(corr_vars):
        for vy in corr_vars[a + 1:]:
            r, s = corr_real.loc[vx, vy], corr_synth.loc[vx, vy]
            if pd.isna(r) or pd.isna(s):
                continue
            pairs.append((abs(r - s), vx, vy, r, s))
    if threshold_mode == "above":
        qualifying = sorted([p for p in pairs if p[0] >= corr_threshold], key=lambda t: -t[0])
    else:
        qualifying = sorted([p for p in pairs if p[0] < corr_threshold], key=lambda t: t[0])
    shown = qualifying[:max_pairs_plotted]

    worst_rows = "".join(
        f"<tr><td>{html.escape(vx)}</td><td>{html.escape(vy)}</td><td class='num'>{r:.2f}</td>"
        f"<td class='num'>{s:.2f}</td><td class='num'>{d:.2f}</td></tr>"
        for d, vx, vy, r, s in sorted(pairs, key=lambda t: -t[0])[:10]
    )
    pair_cards = "".join(
        f'<div class="card wide"><h3>{html.escape(vx)} &times; {html.escape(vy)}</h3>'
        f'<img src="data:image/png;base64,'
        f'{_pair_figure(df_real, df_synth, vx, vy, r, s, colors, scatter_points, font_family)}" alt="{html.escape(vx)} vs {html.escape(vy)}">'
        f'<div class="cap">real r = {r:.2f} &middot; synthetic r = {s:.2f} &middot; |difference| = {d:.2f}</div></div>'
        for d, vx, vy, r, s in shown
    )

    rel = "at or above" if threshold_mode == "above" else "below"
    label = "not preserved" if threshold_mode == "above" else "preserved"
    note = ""
    if len(qualifying) > max_pairs_plotted:
        note = (f'<p class="note">{len(qualifying)} pairs match; the {max_pairs_plotted} '
                f'{"worst" if threshold_mode == "above" else "closest to the threshold"} are shown.</p>')

    # ---- summary numbers
    def _median(kind: str) -> str:
        vals = [i["distance"] for i in infos if i["kind"] == kind and not np.isnan(i["distance"])]
        return f"{np.median(vals):.3f}" if vals else "n/a"

    upper = np.triu_indices(len(corr_vars), k=1)
    mean_diff = float(np.nanmean(diff_matrix.values[upper]))
    n_num = sum(i["kind"] == "numeric" for i in infos)
    kpis = [
        (f"{len(df_real):,}", "real patients"),
        (f"{len(df_synth):,}", "synthetic patients"),
        (f"{len(infos)}", f"variables ({n_num} numeric, {len(infos) - n_num} categorical)"),
        (_median("numeric"), "median distance, numeric"),
        (_median("categorical"), "median distance, categorical"),
        (f"{mean_diff:.3f}", f"mean |correlation difference| ({corr_method})"),
        (f"{sum(p[0] >= corr_threshold for p in pairs)} / {len(pairs)}", f"pairs with |difference| ≥ {corr_threshold:g}"),
    ]
    scores_html, scores_nav = "", ""
    if scores is not None:
        full = scores["full"]
        kpis = [
            (_pct((full["univariate"] + full["bivariate"] + full["trivariate"]) / 3), "accuracy, average of 1, 2 and 3 variables"),
            (f"{full['discriminator_auc']:.3f}", "discriminator AUC (0.5 = indistinguishable)"),
        ] + kpis
        scores_html = _scores_section_html(scores, score_settings["n_bins"])
        scores_nav = '<a href="#scores">Global scores</a>'
    evaluation_html, evaluation_nav = "", ""
    if evaluation_scores is not None:
        evaluation_html = _evaluation_section_html(evaluation_scores["fidelity"], evaluation_scores["privacy"])
        evaluation_nav = '<a href="#evaluation">Fidelity and privacy</a>'
    stages_html, stages_nav = "", ""
    if stage_scores is not None:
        stages_html = _stages_section_html(stage_scores)
        stages_nav = '<a href="#stages">Quality at each stage</a>'
    latents_html, latents_nav = "", ""
    if latent_scores is not None:
        latents_html = _latents_section_html(latent_scores)
        latents_nav = '<a href="#latents">Latent spaces</a>'
    preprocessing_html = (_normal_scores_section_html(normal_scores) + _not_learned_section_html(not_learned)
                          + _few_levels_section_html(few_levels))
    tails_html, tails_nav = "", ""
    if tail_scores is not None:
        tails_html = _tails_section_html(tail_scores)
        tails_nav = '<a href="#tails">Extreme values</a>'
    derived_html, derived_nav = "", ""
    if derived_totals is not None:
        derived_html = _derived_totals_section_html(derived_totals, colors, hist_bins, max_categories, font_family)
        derived_nav = '<a href="#derived-totals">Totals computed after generation</a>'
    kpi_html = "".join(f'<div class="kpi"><div class="v">{v}</div><div class="l">{l}</div></div>' for v, l in kpis)

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>{_CSS}</style>
</head>
<body>
<aside>
  <div class="brand">{html.escape(title)}</div>
  <nav>
    <a href="#summary">Summary</a>
    {evaluation_nav}
    {scores_nav}
    {tails_nav}{derived_nav}
    {latents_nav}
    {stages_nav}
    <a href="#preprocessing">Preprocessing</a>
    <a href="#variables">Variables</a>
    <a href="#distributions">Distributions</a>
    <a href="#correlations">Correlations</a>
    <a href="#pairs">Pairs</a>
  </nav>
  <div class="legend">
    <div><span class="dot" style="background:{colors['original']}"></span>Real</div>
    <div><span class="dia" style="background:{colors['synthetic']}"></span>Synthetic</div>
  </div>
</aside>
<main>
  <section id="summary">
    <h1>{html.escape(title)}</h1>
    <p class="sub">Does the synthetic table look like the real one? Distance 0 means identical distributions.</p>
    <div class="kpis">{kpi_html}</div>
  </section>
{evaluation_html}
{scores_html}
{tails_html}{derived_html}
{latents_html}
{stages_html}
{preprocessing_html}
  <section id="variables">
    <h2>Variables, ranked by distance</h2>
    <p class="note">The two distances are not on the same scale, so each bar is relative to the largest distance of its own metric.</p>
    <table id="vartable">
      <thead><tr><th>Variable</th><th>Type</th><th>Distance</th><th>Metric</th><th>Real</th><th>Synthetic</th></tr></thead>
      <tbody>{''.join(table_rows)}</tbody>
    </table>
  </section>

  <section id="distributions">
    <h2>Distributions</h2>
    <div class="controls">
      <input id="q" type="search" placeholder="Search a variable">
      <button class="on" data-kind="all">All</button>
      <button data-kind="numeric">Numeric</button>
      <button data-kind="categorical">Categorical</button>
      <button id="bydist" type="button">Sort by distance</button>
    </div>
    <div class="grid" id="cards">{''.join(card_html)}</div>
  </section>

  <section id="correlations">
    <h2>Correlations ({corr_method}, {len(corr_vars)} numeric variables)</h2>
    <div class="card wide"><img src="data:image/png;base64,{corr_img}" alt="correlation matrices"></div>
    <h3>Ten pairs with the largest difference</h3>
    <table>
      <thead><tr><th>Variable</th><th>Variable</th><th>Real</th><th>Synthetic</th><th>|Difference|</th></tr></thead>
      <tbody>{worst_rows}</tbody>
    </table>
  </section>

  <section id="pairs">
    <h2>Pairs {label}: |difference| {rel} {corr_threshold:g} ({len(qualifying)} found)</h2>
    {note}
    <div class="grid">{pair_cards}</div>
  </section>
</main>
<script>{_JS}</script>
</body>
</html>
"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(page)

    print(f"[generate_html_report] wrote {output_path} ({len(infos)} variables, {len(shown)} pair plot(s))")
    return output_path


def read_report_inputs(real_csv: str, synthetic_csv: str, patient_id_name: str
                       ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """Read the processed dataset (type row first) and the synthetic table for the report.

    Args:
        real_csv (str): The processed dataset; row 0 holds each column's type.
        synthetic_csv (str): The synthetic table.
        patient_id_name (str): The patient-id column of the processed dataset.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]: The real data, the synthetic data, and the
            type of every column except the patient id ("continue", "ord" or "cat").

    Raises:
        ValueError: If the real dataset has no patient-id column or unknown column types, or the
            synthetic table misses columns of the real dataset.
    """
    raw = pd.read_csv(real_csv, low_memory=False)
    if patient_id_name not in raw.columns:
        raise ValueError(f"{real_csv}: no column named '{patient_id_name}' (patient_id_name)")
    raw = raw[[c for c in raw.columns if not str(c).endswith(OBSERVED_SUFFIX)]]   # helpers: trained, not reported
    type_row = raw.iloc[0]                        # row 0 of the processed dataset: the type of each column
    # every column but the patient id (any text, e.g. "P0001") must be numeric; parsed with pd.to_numeric like
    # the evaluation step (load_typed_real): astype(float) rounds some values to the neighbouring float, and
    # the scores would differ in the last digit
    real = raw.iloc[1:].copy()
    values = [c for c in real.columns if c != patient_id_name]
    real[values] = real[values].apply(pd.to_numeric)
    syn = pd.read_csv(synthetic_csv, low_memory=False)

    column_types = {c: str(type_row[c]) for c in real.columns if c != patient_id_name}
    bad = {c: t for c, t in column_types.items() if t not in ("continue", "ord", "cat")}
    if bad:
        raise ValueError(f"{real_csv}: unknown column types in row 0: {dict(list(bad.items())[:5])}")
    missing = [c for c in real.columns if c != patient_id_name and c not in syn.columns]
    if missing:
        raise ValueError(f"{synthetic_csv} is missing columns of the real dataset: {missing}")
    return real, syn, column_types


def write_report(cfg: Config, experiment: Experiment) -> None:
    """Write the HTML report: fidelity and privacy, global scores, extreme values, latent spaces, quality at
    each stage, distributions and correlations.

    Args:
        cfg (Config): The run config (report, input.patient_id_name).
        experiment (Experiment): The experiment folder (reads the processed and the synthetic data and
            the scores saved by evaluate_fidelity, evaluate_stages, evaluate_tails, evaluate_latents and
            evaluate_privacy, writes diffusion/report.html).

    Raises:
        ValueError: If the inputs are not as expected (see read_report_inputs).
        FileNotFoundError: If evaluate_fidelity, evaluate_stages, evaluate_tails, evaluate_latents or
            evaluate_privacy has not run on this experiment.
    """
    real = experiment.dataset_csv
    synthetic = experiment.synthetic_csv
    output = experiment.report_html
    fidelity_json = experiment.fidelity_scores
    stages_json = experiment.stage_scores
    latents_json = experiment.latent_scores
    tails_json = experiment.tail_scores
    privacy_json = experiment.privacy_scores
    patient_id_name = cfg.input.patient_id_name
    r = cfg.report
    corr_threshold = r.corr_threshold
    threshold_mode = r.threshold_mode
    corr_method = r.corr_method
    max_pairs = r.max_pairs
    accuracy_bins = r.accuracy_bins
    accuracy_max_pairs = r.accuracy_max_pairs
    accuracy_max_triples = r.accuracy_max_triples
    discriminator_folds = r.discriminator_folds
    match_decimals = r.match_decimals
    seed = r.seed

    with open(fidelity_json, encoding="utf-8") as f:
        fidelity = json.load(f)                   # saved by evaluate_fidelity
    with open(stages_json, encoding="utf-8") as f:
        stages = json.load(f)                     # saved by evaluate_stages
    with open(latents_json, encoding="utf-8") as f:
        latents = json.load(f)                    # saved by evaluate_latents
    if not os.path.isfile(tails_json):
        raise FileNotFoundError(f"{tails_json} not found: it is written by the step evaluate_tails")
    with open(tails_json, encoding="utf-8") as f:
        tails = json.load(f)                      # saved by evaluate_tails
    with open(privacy_json, encoding="utf-8") as f:
        privacy = json.load(f)                    # saved by evaluate_privacy
    normal_scores = None                          # saved by build_dataset; absent in older experiments
    if os.path.isfile(experiment.normal_scores_json):
        with open(experiment.normal_scores_json, encoding="utf-8") as f:
            normal_scores = json.load(f)
    not_learned, few_levels, derived_totals = None, None, None    # metadata.json; names and counts, no value
    if os.path.isfile(experiment.metadata_json):
        with open(experiment.metadata_json, encoding="utf-8") as f:
            meta = json.load(f)
        not_learned = meta.get("not_learned")             # keep_dominant only
        few_levels = meta.get("few_level_continuous")     # absent in older experiments
        derived_totals = load_derived_totals(meta, experiment.derived_totals_real_csv,    # decoding.derived_columns
                                             experiment.derived_totals_synthetic_csv)   # only (TEMPORARY)
    real, syn, column_types = read_report_inputs(real, synthetic, patient_id_name)

    generate_html_report(
        df_real=real,
        df_synth=syn,
        exclude=[patient_id_name],
        corr_threshold=corr_threshold,
        threshold_mode=threshold_mode,
        corr_method=corr_method,
        max_pairs_plotted=max_pairs,
        output_path=output,
        column_types=column_types,
        score_settings={
            "n_bins": accuracy_bins, "max_pairs": accuracy_max_pairs,
            "max_triples": accuracy_max_triples, "folds": discriminator_folds,
            "decimals": match_decimals, "seed": seed,
        },
        evaluation_scores={"fidelity": fidelity, "privacy": privacy},
        stage_scores=stages,
        latent_scores=latents,
        tail_scores=tails,
        normal_scores=normal_scores,
        not_learned=not_learned,
        few_levels=few_levels,
        derived_totals=derived_totals,
    )


if __name__ == "__main__":
    run_from_command_line(write_report)
