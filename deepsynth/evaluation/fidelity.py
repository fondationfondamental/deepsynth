"""Fidelity metrics between a real cohort and a synthetic dataset.

Implements the three levels of analysis described for synthetic-data
evaluation:

- Marginal fidelity: per-variable distribution match. Jensen-Shannon
  divergence for categorical/ordinal variables, Wasserstein distance for
  continuous variables.
- Structural fidelity: agreement between the real and synthetic pairwise
  Spearman correlation matrices, summarized with the Frobenius norm of
  their difference.
- Global distributional fidelity: Maximum Mean Discrepancy (RBF kernel,
  unbiased estimator) and a tabular adaptation of the Frechet Inception
  Distance (Frechet distance between the real/synthetic mean and
  covariance of a shared numeric encoding of the data, since there is no
  Inception network for tabular data).

The pipeline step evaluate_fidelity compares the processed dataset (row 0 = column types) with the
synthetic table of the experiment. It prints every score (they are in its log) and saves the scores
of the fidelity table in diffusion/fidelity_scores.json, which the HTML report shows. Alone:

    python -m deepsynth.evaluation.fidelity --config <run config> --experiment experiments/<folder>
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from deepsynth.config import Config
from deepsynth.experiment import Experiment, run_from_command_line
from deepsynth.preprocessing.column_rules import OBSERVED_SUFFIX
from scipy.linalg import sqrtm
from scipy.spatial.distance import jensenshannon
from scipy.stats import chi2_contingency, wasserstein_distance
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import StandardScaler


def mark_missing(df: pd.DataFrame, categorical_cols: list[str]) -> pd.DataFrame:
    """Turn the missing-value code -1 of the categorical/ordinal columns into NaN (in place).

    -1 is how the encoded CSVs store a missing category (an empty raw cell, or a value the
    decoder generated as missing). Every score must see it as missing, not as a category.

    Args:
        df (pd.DataFrame): The data (changed in place).
        categorical_cols (list[str]): Its categorical and ordinal columns.

    Returns:
        pd.DataFrame: The same data frame.
    """
    for c in categorical_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").where(lambda s: s != -1, np.nan)
    return df


def load_typed_real(path):
    """Read the processed dataset for scoring: the typed columns, missing values as NaN.

    The "<name>__observed" helper columns (preprocessing.column_rules keep_dominant) are trained but never
    scored: they are not in the output.

    Args:
        path (str): The processed dataset (row 0 = the type of each column).

    Returns:
        tuple[pd.DataFrame, list[str], list[str], list[str]]: The data, and its continuous, ordinal and nominal
            columns.
    """
    df = pd.read_csv(path, low_memory=False)
    df = df[[c for c in df.columns if not str(c).endswith(OBSERVED_SUFFIX)]]
    metadata = df.iloc[0]
    data = df.iloc[1:].reset_index(drop=True)

    continuous_cols = metadata[metadata == "continue"].index.tolist()
    ordinal_cols = metadata[metadata == "ord"].index.tolist()
    nominal_cols = metadata[metadata == "cat"].index.tolist()
    categorical_cols = ordinal_cols + nominal_cols

    known_cols = [c for c in data.columns if c in continuous_cols or c in categorical_cols]
    data = data[known_cols].reset_index(drop=True)

    for c in continuous_cols:
        data[c] = pd.to_numeric(data[c], errors="coerce")
    mark_missing(data, categorical_cols)

    return data, continuous_cols, ordinal_cols, nominal_cols


def load_synthetic(path, columns, categorical_cols=None):
    df = pd.read_csv(path, low_memory=False)
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"Synthetic dataset is missing columns present in the real one: {missing}")

    # add_type_row.py-style outputs carry a metadata/type row at index 0
    # (e.g. df["some_cat_col"].iloc[0] == "cat"); drop it if present so it
    # isn't treated as a data row.
    first_row = df.iloc[0]
    if (first_row.astype(str).str.strip().isin(["continue", "cat", "ord", "heure", ""])).mean() > 0.5:
        df = df.iloc[1:].reset_index(drop=True)

    df = df[columns].reset_index(drop=True)

    # Mirror load_typed_real's -1 (missing sentinel) -> NaN mapping for
    # categorical/ordinal columns. Without this, a high-missingness column
    # gets compared as "real distribution over observed values only" vs.
    # "synthetic distribution over all values, with -1 counted as its own
    # category" — which manufactures a large artificial JSD on exactly the
    # columns with the highest missingness, unrelated to actual fidelity.
    if categorical_cols:
        mark_missing(df, categorical_cols)

    return df


# ---------------------------------------------------------------- marginal --

def marginal_fidelity(real, synth, continuous_cols, categorical_cols):
    rows = []

    for col in continuous_cols:
        r = real[col].dropna().to_numpy(dtype=float)
        s = pd.to_numeric(synth[col], errors="coerce").dropna().to_numpy(dtype=float)
        if len(r) == 0 or len(s) == 0:
            continue
        rows.append({"column": col, "type": "continuous", "metric": "wasserstein", "value": wasserstein_distance(r, s)})

    for col in categorical_cols:
        r = real[col].dropna()
        s = pd.to_numeric(synth[col], errors="coerce").dropna()
        if len(r) == 0 or len(s) == 0:
            continue
        categories = sorted(set(r.unique()) | set(s.unique()))
        p = r.value_counts(normalize=True).reindex(categories, fill_value=0.0).to_numpy()
        q = s.value_counts(normalize=True).reindex(categories, fill_value=0.0).to_numpy()
        # jensenshannon() returns the JS *distance* (sqrt of the divergence);
        # squaring it back gives the divergence quoted in the fidelity report.
        jsd = jensenshannon(p, q, base=2) ** 2
        rows.append({"column": col, "type": "categorical", "metric": "jensen_shannon", "value": jsd})

    report = pd.DataFrame(rows)
    summary = report.groupby("type")["value"].mean().rename("mean").to_frame()
    return report, summary


# --------------------------------------------------------------- structural --

def cramers_v(x, y):
    """Bias-corrected Cramer's V association between two nominal columns."""
    x = pd.Series(x).dropna()
    y = pd.Series(y).reindex(x.index).dropna()
    x = x.reindex(y.index)
    if len(x) < 2 or x.nunique() < 2 or y.nunique() < 2:
        return 0.0

    confusion = pd.crosstab(x, y)
    chi2 = chi2_contingency(confusion, correction=False)[0]
    n = confusion.to_numpy().sum()
    r, k = confusion.shape

    phi2 = chi2 / n
    phi2corr = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    rcorr = r - (r - 1) ** 2 / (n - 1)
    kcorr = k - (k - 1) ** 2 / (n - 1)
    denom = min(kcorr - 1, rcorr - 1)
    if denom <= 0:
        return 0.0
    return float(np.sqrt(phi2corr / denom))


def correlation_ratio(categories, values):
    """Correlation ratio (eta) between a nominal column and a numeric one:
    the fraction of the numeric column's variance explained by group
    membership. Unlike Pearson/Spearman it doesn't assume the categories
    have a meaningful order."""
    categories = pd.Series(categories)
    values = pd.Series(values)
    mask = categories.notna() & values.notna()
    categories, values = categories[mask], values[mask]
    if len(values) < 2 or categories.nunique() < 2:
        return 0.0

    overall_mean = values.mean()
    ss_total = ((values - overall_mean) ** 2).sum()
    if ss_total <= 0:
        return 0.0

    group_stats = values.groupby(categories).agg(["mean", "count"])
    ss_between = (group_stats["count"] * (group_stats["mean"] - overall_mean) ** 2).sum()
    return float(np.sqrt(max(0.0, ss_between / ss_total)))


def mixed_association_matrix(df, continuous_cols, ordinal_cols, nominal_cols):
    """Pairwise association matrix over mixed column types.

    - continuous/ordinal vs continuous/ordinal: Spearman rank correlation
      (valid since both have a meaningful order).
    - nominal vs nominal: bias-corrected Cramer's V.
    - nominal vs continuous/ordinal: correlation ratio (eta).

    Spearman is signed ([-1, 1]); Cramer's V and the correlation ratio are
    association *strengths* ([0, 1]) since nominal categories have no
    inherent direction. Mixing them in one matrix is the standard approach
    for mixed-type correlation heatmaps (cf. dython's `associations()`).
    """
    ranked_cols = continuous_cols + ordinal_cols
    all_cols = ranked_cols + nominal_cols
    mat = pd.DataFrame(np.eye(len(all_cols)), index=all_cols, columns=all_cols)

    if ranked_cols:
        spearman = df[ranked_cols].apply(pd.to_numeric, errors="coerce").corr(method="spearman")
        mat.loc[ranked_cols, ranked_cols] = spearman

    for i, cat_col in enumerate(nominal_cols):
        for other_cat_col in nominal_cols[i + 1:]:
            v = cramers_v(df[cat_col], df[other_cat_col])
            mat.loc[cat_col, other_cat_col] = v
            mat.loc[other_cat_col, cat_col] = v
        for ranked_col in ranked_cols:
            eta = correlation_ratio(df[cat_col], pd.to_numeric(df[ranked_col], errors="coerce"))
            mat.loc[cat_col, ranked_col] = eta
            mat.loc[ranked_col, cat_col] = eta

    return mat


def structural_fidelity(real, synth, continuous_cols, ordinal_cols, nominal_cols):
    real_assoc = mixed_association_matrix(real, continuous_cols, ordinal_cols, nominal_cols)
    synth_assoc = mixed_association_matrix(synth, continuous_cols, ordinal_cols, nominal_cols)

    diff = (real_assoc - synth_assoc).to_numpy()
    diff = np.nan_to_num(diff, nan=0.0)
    frobenius = float(np.linalg.norm(diff, ord="fro"))
    frobenius_normalized = frobenius / diff.size ** 0.5

    return real_assoc, synth_assoc, {"frobenius_norm": frobenius, "frobenius_norm_normalized": frobenius_normalized}


# -------------------------------------------------------------------- global --

def _encode_numeric(real, synth, continuous_cols, categorical_cols):
    """Shared numeric encoding for MMD/FID: z-scored continuous features (fit
    on the pooled real+synthetic data) plus one-hot categoricals aligned on
    the union of observed categories. Missing values are median/zero-filled
    since these metrics need complete numeric vectors."""
    frames = []

    if continuous_cols:
        real_cont = real[continuous_cols].apply(pd.to_numeric, errors="coerce")
        synth_cont = synth[continuous_cols].apply(pd.to_numeric, errors="coerce")
        pooled = pd.concat([real_cont, synth_cont], axis=0)
        medians = pooled.median()
        real_cont = real_cont.fillna(medians)
        synth_cont = synth_cont.fillna(medians)

        scaler = StandardScaler().fit(pd.concat([real_cont, synth_cont], axis=0))
        real_cont = pd.DataFrame(scaler.transform(real_cont), columns=continuous_cols)
        synth_cont = pd.DataFrame(scaler.transform(synth_cont), columns=continuous_cols)
        frames.append((real_cont, synth_cont))

    if categorical_cols:
        real_cat = real[categorical_cols].apply(pd.to_numeric, errors="coerce")
        synth_cat = synth[categorical_cols].apply(pd.to_numeric, errors="coerce")
        real_oh = []
        synth_oh = []
        for col in categorical_cols:
            categories = sorted(set(real_cat[col].dropna().unique()) | set(synth_cat[col].dropna().unique()))
            r_dummies = pd.get_dummies(real_cat[col].fillna(-1)).reindex(columns=categories + [-1], fill_value=0)
            s_dummies = pd.get_dummies(synth_cat[col].fillna(-1)).reindex(columns=categories + [-1], fill_value=0)
            real_oh.append(r_dummies)
            synth_oh.append(s_dummies)
        real_oh = pd.concat(real_oh, axis=1).reset_index(drop=True)
        synth_oh = pd.concat(synth_oh, axis=1).reset_index(drop=True)
        frames.append((real_oh, synth_oh))

    real_parts = [r.reset_index(drop=True) for r, _ in frames]
    synth_parts = [s.reset_index(drop=True) for _, s in frames]
    X = pd.concat(real_parts, axis=1).to_numpy(dtype=float)
    Y = pd.concat(synth_parts, axis=1).to_numpy(dtype=float)
    return X, Y


def _median_heuristic_gamma(X, Y):
    Z = np.vstack([X, Y])
    idx = np.random.RandomState(0).choice(len(Z), size=min(len(Z), 1000), replace=False)
    sq_dists = np.sum((Z[idx][:, None, :] - Z[idx][None, :, :]) ** 2, axis=-1)
    median_sq = np.median(sq_dists[sq_dists > 0]) if np.any(sq_dists > 0) else 1.0
    return 1.0 / median_sq if median_sq > 0 else 1.0


def mmd_rbf(X, Y, gamma=None):
    """Unbiased squared MMD estimate with an RBF kernel (Gretton et al., 2012)."""
    if gamma is None:
        gamma = _median_heuristic_gamma(X, Y)

    m, n = len(X), len(Y)
    XX = rbf_kernel(X, X, gamma=gamma)
    YY = rbf_kernel(Y, Y, gamma=gamma)
    XY = rbf_kernel(X, Y, gamma=gamma)
    np.fill_diagonal(XX, 0.0)
    np.fill_diagonal(YY, 0.0)

    mmd2 = XX.sum() / (m * (m - 1)) + YY.sum() / (n * (n - 1)) - 2 * XY.sum() / (m * n)
    return float(mmd2)


def frechet_distance(X, Y, n_components=None, eps=1e-6):
    """Frechet distance between two Gaussians fit to X and Y, computed on a
    PCA embedding of the pooled data. Standing in for FID's Inception
    embedding, since tabular data has no equivalent pretrained feature
    extractor."""
    if n_components is None:
        n_components = min(50, X.shape[1], len(X) - 1, len(Y) - 1)
    pca = PCA(n_components=n_components, random_state=0).fit(np.vstack([X, Y]))
    Xe, Ye = pca.transform(X), pca.transform(Y)

    mu1, mu2 = Xe.mean(axis=0), Ye.mean(axis=0)
    sigma1 = np.cov(Xe, rowvar=False) + eps * np.eye(n_components)
    sigma2 = np.cov(Ye, rowvar=False) + eps * np.eye(n_components)

    diff = mu1 - mu2
    covmean = sqrtm(sigma1 @ sigma2)
    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fid = float(diff @ diff + np.trace(sigma1 + sigma2 - 2 * covmean))
    return fid, n_components


def global_fidelity(real, synth, continuous_cols, categorical_cols):
    X, Y = _encode_numeric(real, synth, continuous_cols, categorical_cols)
    mmd2 = mmd_rbf(X, Y)
    fid, n_components = frechet_distance(X, Y)
    return {"mmd2_rbf": mmd2, "frechet_distance": fid, "fid_n_components": n_components}


def save_correlation_matrices(real_corr, synth_corr, outdir):
    """Write the real/synthetic Spearman correlation matrices (and their
    difference) to CSV, plus a side-by-side heatmap PNG for a quick visual
    comparison."""
    os.makedirs(outdir, exist_ok=True)

    real_corr.to_csv(os.path.join(outdir, "real_corr.csv"))
    synth_corr.to_csv(os.path.join(outdir, "synth_corr.csv"))
    diff_corr = real_corr - synth_corr
    diff_corr.to_csv(os.path.join(outdir, "diff_corr.csv"))

    fig, axes = plt.subplots(1, 3, figsize=(24, 8))
    for ax, mat, title, cmap, vlim in [
        (axes[0], real_corr, "Real", "RdBu_r", (-1, 1)),
        (axes[1], synth_corr, "Synthetic", "RdBu_r", (-1, 1)),
        (axes[2], diff_corr, "Real - Synthetic", "RdBu_r", (-1, 1)),
    ]:
        im = ax.imshow(mat.to_numpy(), cmap=cmap, vmin=vlim[0], vmax=vlim[1])
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig_path = os.path.join(outdir, "correlation_heatmaps.png")
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    print(f"Correlation matrices saved to {outdir}/ (real_corr.csv, synth_corr.csv, diff_corr.csv, correlation_heatmaps.png)")


def evaluate_fidelity(cfg: Config, experiment: Experiment) -> None:
    """Compare the synthetic data with the real data: marginal, structural and global fidelity.

    The scores are printed (they are in the step's log); the correlation matrices (real, synthetic,
    difference) and their heatmaps are saved in diffusion/, and the scores of the fidelity table
    in diffusion/fidelity_scores.json (see fidelity_table).

    Args:
        cfg (Config): The run config (not used: every input is a file of the experiment).
        experiment (Experiment): The experiment folder (reads the processed and the synthetic data).
    """
    real = experiment.dataset_csv
    synthetic = experiment.synthetic_csv
    out_dir = experiment.diffusion_dir
    scores_json = experiment.fidelity_scores

    real, continuous_cols, ordinal_cols, nominal_cols = load_typed_real(real)
    categorical_cols = ordinal_cols + nominal_cols
    synth = load_synthetic(synthetic, real.columns.tolist(), categorical_cols=categorical_cols)
    print(f"Real: {real.shape[0]} rows | Synthetic: {synth.shape[0]} rows | {len(continuous_cols)} continuous, {len(categorical_cols)} categorical/ordinal cols")

    print("\n=== Marginal fidelity ===")
    marginal_report, marginal_summary = marginal_fidelity(real, synth, continuous_cols, categorical_cols)
    print(marginal_summary)
    print("\nworst 10 columns (highest divergence/distance):")
    print(marginal_report.sort_values("value", ascending=False).head(10).to_string(index=False))

    print("\n=== Structural fidelity ===")
    real_corr, synth_corr, structural_summary = structural_fidelity(
        real, synth, continuous_cols, ordinal_cols, nominal_cols
    )
    for k, v in structural_summary.items():
        print(f"{k}: {v:.4f}")
    save_correlation_matrices(real_corr, synth_corr, out_dir)

    print("\n=== Global distributional fidelity ===")
    global_summary = global_fidelity(real, synth, continuous_cols, categorical_cols)
    for k, v in global_summary.items():
        print(f"{k}: {v}")

    scores = fidelity_table(len(real), len(synth), marginal_summary, structural_summary, global_summary)
    with open(scores_json, "w", encoding="utf-8") as f:
        json.dump(scores, f, indent=2)
    print(f"\nScores of the fidelity table saved to {scores_json}")


def fidelity_table(n_real: int, n_synthetic: int, marginal_summary: pd.DataFrame,
                   structural_summary: dict[str, float], global_summary: dict[str, float]) -> dict[str, float | int | None]:
    """The scores of the fidelity table (shown by the report), from the three summaries of evaluate_fidelity.

    Args:
        n_real (int): Number of real rows.
        n_synthetic (int): Number of synthetic rows.
        marginal_summary (pd.DataFrame): Mean distance per column type (index "categorical", "continuous").
        structural_summary (dict[str, float]): frobenius_norm and frobenius_norm_normalized.
        global_summary (dict[str, float]): mmd2_rbf, frechet_distance and fid_n_components.

    Returns:
        dict[str, float | int | None]: The scores, unrounded (None for a column type the data does not have).
    """
    def mean_of(kind: str) -> float | None:
        return float(marginal_summary.loc[kind, "mean"]) if kind in marginal_summary.index else None

    return {
        "real_rows": int(n_real),
        "synthetic_rows": int(n_synthetic),
        "categorical_jsd": mean_of("categorical"),        # mean over the categorical and ordinal columns
        "continuous_wasserstein": mean_of("continuous"),   # mean over the continuous columns
        "correlation_frobenius": float(structural_summary["frobenius_norm"]),
        "correlation_frobenius_normalized": float(structural_summary["frobenius_norm_normalized"]),
        "mmd2_rbf": float(global_summary["mmd2_rbf"]),
        "frechet_distance": float(global_summary["frechet_distance"]),
        "fid_n_components": int(global_summary["fid_n_components"]),
    }


if __name__ == "__main__":
    run_from_command_line(evaluate_fidelity)
