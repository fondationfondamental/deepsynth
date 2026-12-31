"""Is the latent space too big? How many directions the patients really use (PCA), and how much is noise.

A diagnostic, not a pipeline step: it trains nothing and changes no file of the experiment. It only
adds diagnostics/latent_pca.json and diagnostics/latent_pca.png. History: docs/EXTREMITIES_BRANCH_HISTORY.md.

Sets analysed (files written by the pipeline):

    joint              joint_latents/latents_joint.npy   what the diffusion trains on (after fusion)
    categorical        joint_latents/latents_cat.npy     the categorical/ordinal VAE's latents
    continuous_draws   joint_latents/latents_cont.npy    the continuous VAE's saved draws mu + sigma * noise
    continuous_mu      re-encoded (deepsynth.evaluation.latents.encode_continuous): the encoder's centres mu
    generated          diffusion/run/X_num_train.npy     the latents the diffusion generated

For each set: the cumulative explained variance, the number of components for 80/90/95/99 %, the
effective dimension (participation ratio), and the same numbers for Gaussian noise of the same shape.
Every set is standardised (each column to mean 0, std 1) before the PCA, except continuous_mu: there a
dead dimension has a tiny spread, and standardising would give it the weight of a useful one.

Also:
    - the noise share of the continuous latents, per dimension, from the encoder:
      mean(sigma^2) / (var(mu) + mean(sigma^2)), and measured on the saved file itself:
      var(saved draw - mu) / var(saved draw). The two differ because the draws were saved from the last
      training epoch, and the re-encoding uses the chosen (best validation) checkpoint.
    - the shell check: the Mahalanobis distance of rows to the real joint cloud. The cloud is fitted on
      half of the real patients; the other half and the generated rows are scored. Both are new to the
      fit, so their distances compare fairly (rows used in the fit come out closer than new rows, a large
      effect when the width is a large share of the number of rows).

Only aggregate numbers are printed and saved: no row, no patient id, no value of a single patient.

    python -m deepsynth.analysis.latent_pca --config <run config> --experiment experiments/<folder>
"""

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from deepsynth.config import Config  # noqa: E402
from deepsynth.experiment import Experiment, run_from_command_line  # noqa: E402

K_GRID = (1, 2, 5, 10, 20, 30, 40, 50, 64, 100, 128, 200, 256, 512)   # components at which the curve is saved
VARIANCE_TARGETS = (0.80, 0.90, 0.95, 0.99)    # components needed for these shares of the variance
SHELL_PERCENTILES = (50, 90, 95, 99)           # percentiles of the Mahalanobis distances
RIDGE = 1e-3                                   # added to the diagonal of the real covariance (shell check)
NOISE_SHARE_CUT = 0.5                          # dimensions with a noise share above this are counted
SEED = 0                                       # noise reference and the half split of the shell check

SETS = (   # name, Experiment attribute (None: re-encoded), step that writes it, standardised before the PCA
    ("joint", "joint_latents", "encode_with_fusion", True),
    ("categorical", "joint_latents_cat", "copy_latents", True),
    ("continuous_draws", "joint_latents_cont", "copy_latents", True),
    ("continuous_mu", None, "train_continuous_vae", False),
    ("generated", "generated_latents", "run_diffusion", True),
)


# ---------------------------------------------------------------------------
# PCA
# ---------------------------------------------------------------------------


def _check_matrix(x: np.ndarray, name: str, min_rows: int = 2) -> None:
    """Refuse an array that is not a finite 2-D matrix with enough rows.

    Args:
        x (np.ndarray): The array.
        name (str): What it is, for the message.
        min_rows (int): The smallest number of rows allowed.

    Raises:
        ValueError: If x is not 2-D, has fewer than min_rows rows or no column, or holds NaN or infinity.
    """
    if x.ndim != 2 or x.shape[0] < min_rows or x.shape[1] < 1:
        raise ValueError(f"{name}: expected a matrix (rows, columns) with at least {min_rows} rows, got shape {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name}: holds missing or infinite values")


def pca_eigenvalues(x: np.ndarray, standardize: bool) -> np.ndarray:
    """The variances along the principal components, largest first.

    Args:
        x (np.ndarray): The data, shape (rows, columns).
        standardize (bool): Scale each column to std 1 first (constant columns are dropped: they have no
            variance to explain).

    Returns:
        np.ndarray: The eigenvalues of the covariance matrix, largest first (at most min(rows - 1, columns)).

    Raises:
        ValueError: If x is not a finite matrix with at least 2 rows, or every column is constant.
    """
    _check_matrix(x, "data")
    centred = x - x.mean(axis=0)
    if standardize:
        std = centred.std(axis=0)
        centred = centred[:, std > 0] / std[std > 0]
    if centred.shape[1] == 0 or not np.any(centred):
        raise ValueError("data: every column is constant, there is no variance to explain")
    singular = np.linalg.svd(centred, compute_uv=False)
    return singular ** 2 / (x.shape[0] - 1)


def explained_variance(eigenvalues: np.ndarray, ks: tuple[int, ...] = K_GRID) -> dict[str, float]:
    """The share of the variance explained by the first k components, for each k of the grid.

    Args:
        eigenvalues (np.ndarray): The eigenvalues, largest first.
        ks (tuple[int, ...]): The numbers of components (those above the number of eigenvalues are skipped).

    Returns:
        dict[str, float]: k (as text) -> cumulative share, between 0 and 1.
    """
    cumulative = np.cumsum(eigenvalues) / eigenvalues.sum()
    return {str(k): float(cumulative[k - 1]) for k in ks if k <= len(eigenvalues)}


def components_for(eigenvalues: np.ndarray, targets: tuple[float, ...] = VARIANCE_TARGETS) -> dict[str, int]:
    """The smallest number of components that explains each share of the variance.

    Args:
        eigenvalues (np.ndarray): The eigenvalues, largest first.
        targets (tuple[float, ...]): The shares, e.g. 0.95.

    Returns:
        dict[str, int]: share (as a percentage text, e.g. "95%") -> number of components.
    """
    cumulative = np.cumsum(eigenvalues) / eigenvalues.sum()
    # the small tolerance keeps a share reached exactly (e.g. 100 %) from failing on rounding
    return {f"{t * 100:g}%": int(np.searchsorted(cumulative, t - 1e-12) + 1) for t in targets}


def effective_dimension(eigenvalues: np.ndarray) -> float:
    """About how many directions carry the spread: the participation ratio (sum λ)^2 / sum λ^2.

    512 equal eigenvalues give 512; one large and the others near 0 give about 1.

    Args:
        eigenvalues (np.ndarray): The eigenvalues.

    Returns:
        float: The effective dimension.
    """
    return float(eigenvalues.sum() ** 2 / (eigenvalues ** 2).sum())


def pca_summary(x: np.ndarray, standardize: bool) -> dict[str, object]:
    """The PCA numbers of one set.

    Args:
        x (np.ndarray): The data, shape (rows, columns).
        standardize (bool): Scale each column to std 1 first.

    Returns:
        dict[str, object]: rows, width, standardized, explained_variance (k -> share),
            components_for (share -> k) and effective_dimension.

    Raises:
        ValueError: If x is not a finite matrix with at least 2 rows, or every column is constant.
    """
    eigenvalues = pca_eigenvalues(x, standardize)
    return {
        "rows": int(x.shape[0]),
        "width": int(x.shape[1]),
        "standardized": standardize,
        "explained_variance": explained_variance(eigenvalues),
        "components_for": components_for(eigenvalues),
        "effective_dimension": effective_dimension(eigenvalues),
    }


def noise_reference(rows: int, width: int, standardize: bool, seed: int = SEED) -> dict[str, object]:
    """The PCA numbers of Gaussian noise of the same shape: what sampling noise alone gives.

    Args:
        rows (int): Number of rows.
        width (int): Number of columns.
        standardize (bool): Same choice as for the set it is compared with.
        seed (int): The seed.

    Returns:
        dict[str, object]: As pca_summary.
    """
    rng = np.random.default_rng([seed, rows, width])
    return pca_summary(rng.standard_normal((rows, width)), standardize)


# ---------------------------------------------------------------------------
# Noise share of the continuous latents
# ---------------------------------------------------------------------------


def _share_summary(shares: np.ndarray) -> dict[str, float | int | None]:
    """Mean, median and count above NOISE_SHARE_CUT of per-dimension shares (NaN = undefined, left out).

    Args:
        shares (np.ndarray): One share per dimension, NaN where undefined.

    Returns:
        dict[str, float | int | None]: dimensions, undefined, mean, median, above_cut, cut.
    """
    defined = shares[~np.isnan(shares)]
    return {
        "dimensions": int(len(shares)),
        "undefined": int(np.isnan(shares).sum()),
        "mean": float(defined.mean()) if defined.size else None,
        "median": float(np.median(defined)) if defined.size else None,
        "above_cut": int((defined > NOISE_SHARE_CUT).sum()),
        "cut": NOISE_SHARE_CUT,
    }


def noise_share(mu: np.ndarray, logvar: np.ndarray) -> dict[str, float | int | None]:
    """How much of each dimension's spread in a draw mu + sigma * noise is the noise, from the encoder.

    Per dimension: mean(sigma^2) / (var(mu) + mean(sigma^2)). 0 when sigma = 0, 1 when mu is the same for
    every patient. Undefined (left out, counted) when both are 0.

    Args:
        mu (np.ndarray): The encoder's means, shape (patients, dimensions).
        logvar (np.ndarray): The encoder's log-variances, same shape.

    Returns:
        dict[str, float | int | None]: See _share_summary.

    Raises:
        ValueError: If the arrays are not finite matrices of the same shape.
    """
    _check_matrix(mu, "mu")
    _check_matrix(logvar, "logvar")
    if mu.shape != logvar.shape:
        raise ValueError(f"mu and logvar must have the same shape, got {mu.shape} and {logvar.shape}")
    noise = np.exp(logvar).mean(axis=0)
    total = mu.var(axis=0) + noise
    with np.errstate(invalid="ignore", divide="ignore"):
        shares = np.where(total > 0, noise / total, np.nan)
    return _share_summary(shares)


def draw_noise_share(draws: np.ndarray, mu: np.ndarray) -> dict[str, float | int | None]:
    """How much of each dimension's spread in the saved draws is not the patient's centre mu.

    Per dimension: var(draw - mu) / var(draw), measured on the saved file itself. Undefined (left out,
    counted) when the draws of a dimension are constant.

    Args:
        draws (np.ndarray): The saved latents, shape (patients, dimensions).
        mu (np.ndarray): The re-encoded means of the same patients, in the same order, same shape.

    Returns:
        dict[str, float | int | None]: See _share_summary.

    Raises:
        ValueError: If the arrays are not finite matrices of the same shape.
    """
    _check_matrix(draws, "saved draws")
    _check_matrix(mu, "mu")
    if draws.shape != mu.shape:
        raise ValueError(f"the saved draws and mu must have the same shape, got {draws.shape} and {mu.shape}")
    total = draws.var(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        shares = np.where(total > 0, (draws - mu).var(axis=0) / total, np.nan)
    return _share_summary(shares)


# ---------------------------------------------------------------------------
# Shell check
# ---------------------------------------------------------------------------


def mahalanobis(rows: np.ndarray, mean: np.ndarray, covariance: np.ndarray) -> np.ndarray:
    """The Mahalanobis distance of each row to a cloud of a given mean and covariance.

    Args:
        rows (np.ndarray): The rows, shape (n, width).
        mean (np.ndarray): The mean of the cloud, shape (width,).
        covariance (np.ndarray): Its covariance (positive definite), shape (width, width).

    Returns:
        np.ndarray: One distance per row.
    """
    centred = rows - mean
    lower = np.linalg.cholesky(covariance)
    solved = np.linalg.solve(lower, centred.T)        # L^-1 (x - m): its squared norm is the squared distance
    return np.sqrt((solved ** 2).sum(axis=0))


def shell_check(real: np.ndarray, generated: np.ndarray, ridge: float = RIDGE,
                seed: int = SEED) -> dict[str, object]:
    """Do the generated rows reach the outer shell of the real cloud? Percentiles of Mahalanobis distances.

    The mean and covariance (+ ridge * I) are fitted on a random half of the real rows; the other half and
    the generated rows are scored, so neither was used in the fit.

    Args:
        real (np.ndarray): The real latents, shape (patients, width).
        generated (np.ndarray): The generated latents, shape (rows, width).
        ridge (float): Added to the diagonal of the covariance.
        seed (int): The seed of the half split.

    Returns:
        dict[str, object]: fit_rows, real_rows, generated_rows, ridge, real and generated (percentile ->
            distance), and generated_over_real (percentile -> ratio; below 1: the generated rows stay closer
            to the centre than real patients).

    Raises:
        ValueError: If the arrays are not finite matrices of the same width, with at least 4 real rows.
    """
    _check_matrix(real, "real latents", min_rows=4)
    _check_matrix(generated, "generated latents", min_rows=1)
    if real.shape[1] != generated.shape[1]:
        raise ValueError(f"real and generated latents must have the same width, got {real.shape[1]} and "
                         f"{generated.shape[1]}")
    order = np.random.default_rng(seed).permutation(len(real))
    fit, held_out = real[order[:len(real) // 2]], real[order[len(real) // 2:]]
    mean = fit.mean(axis=0)
    covariance = np.cov(fit, rowvar=False).reshape(real.shape[1], real.shape[1]) + ridge * np.eye(real.shape[1])
    real_pct = np.percentile(mahalanobis(held_out, mean, covariance), SHELL_PERCENTILES)
    generated_pct = np.percentile(mahalanobis(generated, mean, covariance), SHELL_PERCENTILES)
    return {
        "fit_rows": int(len(fit)),
        "real_rows": int(len(held_out)),
        "generated_rows": int(len(generated)),
        "ridge": ridge,
        "real": {str(p): float(v) for p, v in zip(SHELL_PERCENTILES, real_pct)},
        "generated": {str(p): float(v) for p, v in zip(SHELL_PERCENTILES, generated_pct)},
        "generated_over_real": {str(p): float(g / r) for p, g, r in zip(SHELL_PERCENTILES, generated_pct, real_pct)},
    }


# ---------------------------------------------------------------------------
# Everything, and the outputs
# ---------------------------------------------------------------------------


def analyze(sets: dict[str, tuple[np.ndarray, bool]], mu: np.ndarray, logvar: np.ndarray) -> dict[str, object]:
    """Every number of the diagnostic (the content of latent_pca.json).

    Args:
        sets (dict[str, tuple[np.ndarray, bool]]): Set name -> (its latents, standardised before the PCA).
            Must hold "joint", "continuous_draws" and "generated".
        mu (np.ndarray): The re-encoded continuous means, rows in the order of continuous_draws.
        logvar (np.ndarray): The re-encoded continuous log-variances, same shape.

    Returns:
        dict[str, object]: settings, sets (name -> PCA numbers and noise_reference), continuous_noise_share
            (from_encoder, saved_draws_vs_mu) and shell.

    Raises:
        ValueError: If a set is not a finite matrix, or the shapes do not match.
    """
    out_sets = {}
    for name, (x, standardize) in sets.items():
        summary = pca_summary(x, standardize)
        summary["noise_reference"] = noise_reference(x.shape[0], x.shape[1], standardize)
        out_sets[name] = summary
    return {
        "settings": {"k_grid": list(K_GRID), "variance_targets": list(VARIANCE_TARGETS),
                     "shell_percentiles": list(SHELL_PERCENTILES), "ridge": RIDGE, "seed": SEED},
        "sets": out_sets,
        "continuous_noise_share": {"from_encoder": noise_share(mu, logvar),
                                   "saved_draws_vs_mu": draw_noise_share(sets["continuous_draws"][0], mu)},
        "shell": shell_check(sets["joint"][0], sets["generated"][0]),
    }


def describe(result: dict[str, object]) -> str:
    """The printed summary: one line per set, the noise shares, the shell check.

    Args:
        result (dict[str, object]): The output of analyze.

    Returns:
        str: The text.
    """
    lines = ["=== How many directions do the patients use? (PCA; noise reference = Gaussian noise of the same shape) ==="]
    for name, s in result["sets"].items():
        ref = s["noise_reference"]
        lines.append(f"{name:<17} width {s['width']:>3}: 95% at {s['components_for']['95%']:>3} components "
                     f"(noise: {ref['components_for']['95%']}), effective dimension {s['effective_dimension']:.1f} "
                     f"(noise: {ref['effective_dimension']:.1f})")
    share = result["continuous_noise_share"]
    lines += ["", "=== Continuous latents: share of each dimension's spread that is random noise ==="]
    for label, key in (("from the encoder (mean sigma^2 vs var mu)", "from_encoder"),
                       ("measured on the saved draws (draw - mu)", "saved_draws_vs_mu")):
        s = share[key]
        lines.append(f"{label}: mean {s['mean']:.2f}, median {s['median']:.2f}, "
                     f"{s['above_cut']} of {s['dimensions']} dimensions above {s['cut']:g}")
    shell = result["shell"]
    lines += ["", "=== Shell check: distance to the centre of the real cloud (fitted on half the real patients) ==="]
    for p in shell["real"]:
        lines.append(f"p{p}: real {shell['real'][p]:.1f}, generated {shell['generated'][p]:.1f} "
                     f"(generated / real = {shell['generated_over_real'][p]:.2f})")
    lines.append("generated / real below 1 at p95/p99: the diffusion makes too few atypical latents.")
    return "\n".join(lines)


def plot_curves(result: dict[str, object], path: str) -> None:
    """The cumulative explained variance of every set, with its noise reference dashed.

    Args:
        result (dict[str, object]): The output of analyze.
        path (str): The PNG to write.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (name, s) in enumerate(result["sets"].items()):
        color = f"C{i}"
        for summary, style, label in ((s, "-", name), (s["noise_reference"], "--", None)):
            ks = [int(k) for k in summary["explained_variance"]]
            ax.plot(ks, list(summary["explained_variance"].values()), style, color=color, marker="o", ms=3, label=label)
    ax.set_xscale("log")
    ax.set_xlabel("number of components (log scale)")
    ax.set_ylabel("cumulative explained variance")
    ax.set_ylim(0, 1.01)
    ax.grid(alpha=0.3)
    ax.legend(title="solid: set; dashed: Gaussian noise, same shape", fontsize=8, title_fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _required(path: str, step: str) -> str:
    """A file the diagnostic needs, which must exist.

    Args:
        path (str): The file.
        step (str): The step that writes it, for the error message.

    Returns:
        str: The same path.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path} not found: it is written by the step {step}")
    return path


def latent_pca(cfg: Config, experiment: Experiment) -> None:
    """Measure how many directions the latents of an experiment use, and how much of them is noise.

    Args:
        cfg (Config): The run config (not used: every input is a file of the experiment).
        experiment (Experiment): The experiment folder (reads the latents, the continuous VAE; writes
            diagnostics/latent_pca.json and diagnostics/latent_pca.png).

    Raises:
        FileNotFoundError: If a file is missing (the message names the step that writes it).
        ValueError: If the latents do not have the expected shapes.
    """
    from deepsynth.evaluation.latents import encode_continuous   # loads torch and the VAE code: only here

    paths = {name: _required(getattr(experiment, attribute), step)
             for name, attribute, step, _ in SETS if attribute is not None}
    run, mu, logvar = encode_continuous(experiment)
    sets = {}
    for name, attribute, _, standardize in SETS:
        x = mu if attribute is None else np.load(paths[name])
        sets[name] = (np.asarray(x, dtype=np.float64), standardize)
    if sets["continuous_draws"][0].shape != mu.shape:
        raise ValueError(f"{paths['continuous_draws']} has shape {sets['continuous_draws'][0].shape}, the re-encoded "
                         f"continuous latents {mu.shape}: they must be the same patients, in the same order")

    result = analyze(sets, mu.astype(np.float64), logvar.astype(np.float64))
    result["continuous_noise_share"]["run"] = run
    result["files"] = {name: Path(path).relative_to(experiment.root).as_posix() for name, path in paths.items()}

    os.makedirs(experiment.diagnostics_dir, exist_ok=True)
    with open(experiment.latent_pca_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    plot_curves(result, experiment.latent_pca_png)
    print(describe(result))
    print(f"\nSaved {experiment.latent_pca_json} and {experiment.latent_pca_png}")


if __name__ == "__main__":
    run_from_command_line(latent_pca)
