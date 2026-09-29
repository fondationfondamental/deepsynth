"""
Publication-quality univariate distribution comparison plots (original vs synthetic),
plus a standalone HTML report covering:
  1. every shared variable's univariate distribution (original vs synthetic), and
  2. pairwise correlation structure (original vs synthetic correlation matrices,
     with automatic drill-down bivariate density plots for pairs whose correlation
     falls on the chosen side of a threshold).

Mirrors the original/synthetic overlay style used in mostlyai-qa HTML reports
(KDE for numeric columns, side-by-side bars for categorical columns), but rendered
with matplotlib so you have full control over colors, fonts, and layout for a
figure in an academic paper.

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
        corr_threshold=0.5,      # pairs matching threshold_mode get a drill-down plot
        threshold_mode="below",  # "below" -> |corr| < threshold, "above" -> |corr| >= threshold
    )
"""

from __future__ import annotations

import base64
import io
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde
from matplotlib.colors import LinearSegmentedColormap

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.optimize import linear_sum_assignment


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


def _fig_to_base64(fig, dpi: int = 130) -> str:
    """Render a matplotlib figure to a base64-encoded PNG string (for inline <img> embedding)."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def _univariate_panel_base64(
    col: str,
    ori: pd.Series,
    syn: pd.Series,
    colors: dict,
    fill_alpha: float,
    max_categories: int,
    font_family: str,
    min_unique_numeric: int = 8,
) -> str:
    """Render a single variable's original-vs-synthetic panel and return it as base64 PNG."""
    plt.rcParams["font.family"] = font_family
    fig, ax = plt.subplots(figsize=(3.6, 2.4))

    if _is_numeric(ori, min_unique=min_unique_numeric) and _is_numeric(syn, min_unique=min_unique_numeric):
        _plot_numeric(ax, ori, syn, colors, fill_alpha)
    else:
        _plot_categorical(ax, _categorical_labels(ori), _categorical_labels(syn), colors, max_categories)

    ax.set_title(col, fontsize=10)
    ax.tick_params(labelsize=7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return _fig_to_base64(fig)


def _variable_summary(ori: pd.Series, syn: pd.Series, min_unique_numeric: int = 8) -> str:
    """One-line descriptive stat (mean±std, or top category share) to caption each panel."""
    if _is_numeric(ori, min_unique=min_unique_numeric) and _is_numeric(syn, min_unique=min_unique_numeric):
        o = pd.to_numeric(ori, errors="coerce").dropna().astype(float)
        s = pd.to_numeric(syn, errors="coerce").dropna().astype(float)
        if len(o) == 0 or len(s) == 0:
            return "insufficient data"
        return f"mean±sd — original: {o.mean():.2f}±{o.std():.2f} | synthetic: {s.mean():.2f}±{s.std():.2f}"
    o_pct = _categorical_labels(ori).value_counts(normalize=True, dropna=False)
    s_pct = _categorical_labels(syn).value_counts(normalize=True, dropna=False)
    if o_pct.empty:
        return "insufficient data"
    top_cat = o_pct.index[0]
    s_share = s_pct.get(top_cat, 0.0)
    return f"top category '{top_cat}' — original: {o_pct.iloc[0]:.1%} | synthetic: {s_share:.1%}"


def compute_correlation_matrices(
    df_real: pd.DataFrame,
    df_synth: pd.DataFrame,
    variables: list[str] | None = None,
    exclude: list[str] | None = None,
    method: str = "pearson",
    min_unique_numeric: int = 8,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """
    Computes the pairwise correlation matrix (pandas `.corr`, pairwise-complete)
    for `variables` independently on df_real and df_synth, restricted to columns
    that are numeric (by content and cardinality) in BOTH frames.

    If `variables` is None, auto-detects via get_common_numeric_vars.
    """
    if variables is None:
        common_vars = get_common_numeric_vars(df_real, df_synth, exclude=exclude, min_unique=min_unique_numeric)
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


def _plot_corr_heatmap_base64(
    corr_real: pd.DataFrame,
    corr_synth: pd.DataFrame,
    colors: dict,
    figsize_per_panel: tuple[float, float] = (5.0, 4.2),
) -> str:
    """Renders real / synthetic / |difference| correlation matrices side by side."""
    variables = corr_real.columns.tolist()
    n = len(variables)
    tick_fontsize = 6 if n <= 25 else max(3, int(150 / n))

    diff = (corr_real - corr_synth).abs()

    fig, axes = plt.subplots(1, 3, figsize=(figsize_per_panel[0] * 3, figsize_per_panel[1]))
    panels = [
        (corr_real, "Original", "RdBu_r", -1, 1),
        (corr_synth, "Synthetic", "RdBu_r", -1, 1),
        (diff, "|Original − Synthetic|", "Reds", 0, 1),
    ]
    for ax, (mat, title, cmap, vmin, vmax) in zip(axes, panels):
        im = ax.imshow(mat.values, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(variables, rotation=90, fontsize=tick_fontsize)
        ax.set_yticklabels(variables, fontsize=tick_fontsize)
        ax.set_title(title, fontsize=10)
        fig.colorbar(im, ax=ax, shrink=0.75)

    fig.tight_layout()
    return _fig_to_base64(fig, dpi=150)


def _quantile_edges(series: pd.Series, n_bins: int = 8) -> np.ndarray:
    """
    Quantile-based bin edges from one (typically the original) series, with
    the outer edges opened to ±inf so every value — including future
    out-of-range synthetic draws — falls into some bin. Duplicate edges
    (heavy ties / low-cardinality data) collapse naturally via np.unique,
    so you may get fewer than n_bins effective bins.
    """
    values = pd.to_numeric(series, errors="coerce").dropna().to_numpy()
    edges = np.unique(np.quantile(values, np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def _bin_indices(series: pd.Series, edges: np.ndarray) -> np.ndarray:
    """Bins values against shared `edges`; missing values get index -1 (their own 'n/a' bin)."""
    values = pd.to_numeric(series, errors="coerce").to_numpy()
    idx = np.digitize(values, edges[1:-1], right=False)
    return np.where(np.isnan(values), -1, idx)


def _joint_bin_table(x_idx: np.ndarray, y_idx: np.ndarray, n_x: int, n_y: int) -> np.ndarray:
    """
    Joint proportion table (sums to 1 over all cells), with an extra final
    row/column reserved for 'n/a' (missing) values, so shape is (n_y+1, n_x+1).
    Row 0 = top = highest y-bin; last row = n/a. Left-to-right = ascending x-bin,
    last column = n/a.
    """
    table = np.zeros((n_y + 1, n_x + 1))
    xi = np.where(x_idx < 0, n_x, x_idx)
    yi = np.where(y_idx < 0, n_y, y_idx)
    for a, b in zip(yi, xi):
        table[a, b] += 1
    total = table.sum()
    return table / total if total else table


def _edge_labels(edges: np.ndarray) -> list[str]:
    return [f"\u2265 {e:.2g}" for e in edges[:-1]]


def _pairwise_binheatmap_base64(
    df_real: pd.DataFrame,
    df_synth: pd.DataFrame,
    var_x: str,
    var_y: str,
    n_bins: int = 8,
) -> tuple[str, float] | None:
    """
    Binned bivariate heatmap ('mostlyai-qa style'): quantile-bins each variable
    using edges derived from the ORIGINAL data (so both panels share the same
    grid), then shows the joint proportion table as a heatmap — grey for
    original, green for synthetic, on a shared color scale for fair comparison.
    A row/column for missing values ('n/a') is included whenever either
    variable has any nulls.

    Returns (base64_png, overlap) where `overlap` is the histogram-intersection
    between the two joint tables (sum of per-cell minimums, in [0, 1]) — a
    quick "how similar are these two joint distributions" score, shown as a
    percentage in the panel title.
    """
    x_edges = _quantile_edges(df_real[var_x], n_bins=n_bins)
    y_edges = _quantile_edges(df_real[var_y], n_bins=n_bins)
    if len(x_edges) < 2 or len(y_edges) < 2:
        return None

    x_real_idx = _bin_indices(df_real[var_x], x_edges)
    y_real_idx = _bin_indices(df_real[var_y], y_edges)
    x_synth_idx = _bin_indices(df_synth[var_x], x_edges)
    y_synth_idx = _bin_indices(df_synth[var_y], y_edges)

    n_x, n_y = len(x_edges) - 1, len(y_edges) - 1
    table_real = _joint_bin_table(x_real_idx, y_real_idx, n_x, n_y)
    table_synth = _joint_bin_table(x_synth_idx, y_synth_idx, n_x, n_y)

    has_na = (x_real_idx < 0).any() or (y_real_idx < 0).any() or (x_synth_idx < 0).any() or (y_synth_idx < 0).any()
    if not has_na:
        table_real, table_synth = table_real[:-1, :-1], table_synth[:-1, :-1]
        n_x_shown, n_y_shown = n_x, n_y
    else:
        n_x_shown, n_y_shown = n_x + 1, n_y + 1

    overlap = float(np.minimum(table_real, table_synth).sum())

    x_labels = _edge_labels(x_edges) + (["(n/a)"] if has_na else [])
    y_labels = (_edge_labels(y_edges) + (["(n/a)"] if has_na else []))[::-1]  # highest at top

    vmax = max(table_real.max(), table_synth.max()) or 1.0

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.2))
    for ax, table, title, cmap in [
        (axes[0], table_real[::-1, :], "Original", "Greys"),
        (axes[1], table_synth[::-1, :], "Synthetic", "Greens"),
    ]:
        ax.imshow(table, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
        ax.set_xticks(range(n_x_shown))
        ax.set_yticks(range(n_y_shown))
        ax.set_xticklabels(x_labels, rotation=90, fontsize=6)
        ax.set_yticklabels(y_labels, fontsize=6)
        ax.set_title(title, fontsize=9)

    axes[0].set_ylabel(var_y, fontsize=8)
    fig.suptitle(f"{var_x} ~ {var_y}   {overlap:.1%} overlap", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _fig_to_base64(fig, dpi=130), overlap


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
    n_bins: int = 8,
    max_categories: int = 10,
    fill_alpha: float = 0.18,
    font_family: str = "serif",
    output_path: str = "synthetic_data_report.html",
    title: str = "Original vs Synthetic Data Report",
    min_unique_numeric: int = 8,
) -> str:
    """
    Builds a self-contained HTML report (all images inlined as base64, no external
    files needed) covering:

      1. Univariate distributions for every shared variable (or `columns` if given),
         original vs synthetic overlaid — KDE for numeric, grouped bars for categorical.
      2. Correlation evaluation: original / synthetic / |difference| correlation
         heatmaps over all shared numeric variables.
      3. Drill-down plots for each pair of numeric variables whose real-vs-synthetic
         correlation DISCREPANCY, diff = |corr_real(x,y) - corr_synth(x,y)| (signed
         difference, so a sign flip — e.g. 0.6 in real vs -0.6 in synthetic —
         correctly counts as a huge discrepancy rather than cancelling out),
         matches `threshold_mode`:
           - threshold_mode="above" (the default): pairs with diff >= corr_threshold
             — i.e. the relationship was NOT well preserved by the synthetic data.
             This is normally what you want: it flags the pairs most worth checking.
           - threshold_mode="below": pairs with diff < corr_threshold, i.e. the
             relationship WAS well preserved (rarely useful, but available).
         Capped at `max_pairs_plotted` pairs, worst discrepancy first, to keep the
         report a reasonable size — increase if you want more.
         Each drill-down is a binned bivariate heatmap (mostlyai-qa style): both
         variables are quantile-binned into `n_bins` bins (edges from the original
         data, shared by both panels), and the joint proportion table is shown as
         a grey (original) vs. green (synthetic) heatmap on the same color scale,
         with a headline "% overlap" (histogram intersection of the two joint
         tables — 100% would mean identical joint distributions).

    `min_unique_numeric`: a column needs at least this many distinct non-null
    values (in both df_real and df_synth) to be treated as numeric rather than
    categorical everywhere in this report — filters out small-integer-coded
    categorical variables common in processed datasets (e.g. sex, diagnosis
    codes stored as 0/1/2).

    Parameters mirror `plot_univariate_comparison` where applicable.

    Returns the output_path written.
    """
    colors = colors or {"original": "#4C4C4C", "synthetic": "#3366CC"}
    if threshold_mode not in ("below", "above"):
        raise ValueError("threshold_mode must be 'below' or 'above'")

    exclude = exclude or []
    if columns is None:
        columns = [c for c in df_real.columns if c in df_synth.columns and c not in exclude]
    else:
        missing = [c for c in columns if c not in df_real.columns or c not in df_synth.columns]
        if missing:
            warnings.warn(f"Dropping columns not present in both frames: {missing}")
        columns = [c for c in columns if c in df_real.columns and c in df_synth.columns]

    # ---- 1. Univariate section ----
    univariate_cards = []
    for col in columns:
        try:
            img_b64 = _univariate_panel_base64(
                col, df_real[col], df_synth[col], colors, fill_alpha, max_categories, font_family,
                min_unique_numeric=min_unique_numeric,
            )
            caption = _variable_summary(df_real[col], df_synth[col], min_unique_numeric=min_unique_numeric)
        except Exception as exc:  # keep one bad column from killing the whole report
            warnings.warn(f"Skipping '{col}' in univariate section: {exc}")
            continue
        univariate_cards.append(
            f'<div class="card"><img src="data:image/png;base64,{img_b64}" alt="{col}">'
            f'<div class="caption">{caption}</div></div>'
        )

    # ---- 2. Correlation evaluation section ----
    corr_section_html = ""
    pairs_section_html = ""
    try:
        corr_real, corr_synth, corr_vars = compute_correlation_matrices(
            df_real, df_synth, variables=columns, exclude=exclude, method=corr_method,
            min_unique_numeric=min_unique_numeric,
        )
        heatmap_b64 = _plot_corr_heatmap_base64(corr_real, corr_synth, colors)
        corr_section_html = (
            f'<h2>Correlation evaluation ({corr_method}, {len(corr_vars)} numeric variables)</h2>'
            f'<div class="card wide"><img src="data:image/png;base64,{heatmap_b64}" '
            f'alt="correlation heatmaps"></div>'
        )

        # Rank pairs by discrepancy between real and synthetic correlation, so if we
        # have to truncate we keep the worst-preserved relationships first.
        pairs = []
        for i, vx in enumerate(corr_vars):
            for vy in corr_vars[i + 1:]:
                r = corr_real.loc[vx, vy]
                s = corr_synth.loc[vx, vy]
                if pd.isna(r) or pd.isna(s):
                    continue
                diff = abs(r - s)  # signed diff, so a sign flip counts as a big discrepancy
                qualifies = (diff >= corr_threshold) if threshold_mode == "above" else (diff < corr_threshold)
                if qualifies:
                    pairs.append((diff, vx, vy, r, s))

        # worst discrepancy first when flagging poorly-preserved pairs; otherwise
        # closest-to-threshold first (most informative among the "well preserved" set)
        if threshold_mode == "above":
            pairs.sort(key=lambda t: t[0], reverse=True)
        else:
            pairs.sort(key=lambda t: t[0])
        n_qualifying = len(pairs)
        pairs = pairs[:max_pairs_plotted]

        pair_cards = []
        for _, vx, vy, r, s in pairs:
            result = _pairwise_binheatmap_base64(df_real, df_synth, vx, vy, n_bins=n_bins)
            if result is None:
                continue
            img_b64, overlap = result
            pair_cards.append(
                f'<div class="card wide"><img src="data:image/png;base64,{img_b64}" '
                f'alt="{vx} vs {vy}">'
                f'<div class="caption">{vx} vs {vy} — corr original: {r:.2f} | synthetic: {s:.2f} '
                f'| |diff|: {abs(r - s):.2f} | joint-distribution overlap: {overlap:.1%}</div></div>'
            )

        rel = "at/above" if threshold_mode == "above" else "below"
        label = "poorly preserved" if threshold_mode == "above" else "well preserved"
        note = ""
        if n_qualifying > max_pairs_plotted:
            note = (
                f'<p class="note">{n_qualifying} pairs matched (|corr diff| {rel} {corr_threshold}); '
                f'showing the {max_pairs_plotted} worst. Raise max_pairs_plotted to see more.</p>'
            )
        pairs_section_html = (
            f'<h2>Pairs {label}: |corr_real − corr_synth| {rel} {corr_threshold} ({n_qualifying} found)</h2>'
            + note
            + '<div class="grid">' + "".join(pair_cards) + "</div>"
        )
    except ValueError as exc:
        corr_section_html = f'<h2>Correlation evaluation</h2><p class="note">{exc}</p>'

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
  body {{ font-family: {font_family}, sans-serif; margin: 2rem; color: #222; background: #fafafa; }}
  h1 {{ margin-bottom: 0.2rem; }}
  h2 {{ margin-top: 2.5rem; border-bottom: 1px solid #ddd; padding-bottom: 0.3rem; }}
  .meta {{ color: #666; font-size: 0.9rem; margin-bottom: 1.5rem; }}
  .legend {{ display: flex; gap: 1.5rem; align-items: center; margin-bottom: 1rem; font-size: 0.9rem; }}
  .swatch {{ display: inline-block; width: 12px; height: 12px; border-radius: 2px; margin-right: 6px; vertical-align: middle; }}
  .grid {{ display: flex; flex-wrap: wrap; gap: 1rem; }}
  .card {{ background: white; border: 1px solid #e2e2e2; border-radius: 8px; padding: 0.6rem; box-shadow: 0 1px 2px rgba(0,0,0,0.04); }}
  .card img {{ display: block; max-width: 100%; height: auto; }}
  .card.wide {{ flex-basis: 100%; }}
  .caption {{ font-size: 0.78rem; color: #444; margin-top: 0.4rem; text-align: center; }}
  .note {{ color: #a15c00; font-size: 0.9rem; }}
</style>
</head>
<body>
  <h1>{title}</h1>
  <p class="meta">Original: {len(df_real):,} rows &middot; Synthetic: {len(df_synth):,} rows &middot;
     {len(columns)} shared variable(s) evaluated</p>
  <div class="legend">
    <span><span class="swatch" style="background:{colors['original']}"></span>Original</span>
    <span><span class="swatch" style="background:{colors['synthetic']}"></span>Synthetic</span>
  </div>

  <h2>Univariate distributions</h2>
  <div class="grid">
    {''.join(univariate_cards)}
  </div>

  {corr_section_html}

  {pairs_section_html}
</body>
</html>
"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"[generate_html_report] wrote {output_path} "
          f"({len(univariate_cards)} univariate panel(s))")
    return output_path


if __name__ == "__main__":
    exp = 'lou'
    trn = pd.read_csv(f"data/BP_processed_{exp}.csv")
    trn = trn[1:].astype(np.float64)  # drop first row with type info
    syn = pd.read_csv(f"exp_{exp}/diffusion/synthetic_data_full.csv")

    generate_html_report(
        df_real=trn,
        df_synth=syn,
        corr_threshold=0.2,       # flag pairs whose real/synth correlation differs by >= 0.2
        threshold_mode="above",
        output_path=f"exp_{exp}/synthetic_data_report_1.5.html",
    )