"""Extreme values (tails): are the very high and very low values of the real data kept by every stage?

The usual fidelity scores average over the whole distribution, so a synthetic table can score well
and still have no patient as extreme as the real ones. This step looks only at the ends of each
distribution. How every metric works and how to read it: docs/TAIL_METRICS.html.

The reference is the real data BEFORE the preprocessing clip (preprocessing.clip_percentiles), read
from the input files in memory (deepsynth.preprocessing.build_dataset.load_raw_continuous): the
processed dataset is already clipped and would hide that loss. Every stage table is brought back to
original units with the quantile transformers of the experiment, then compared with it:

    Preprocessing (real, clipped)   processed/dataset.csv              the clip alone
    Continuous VAE                  vae_continue/reconstructed_cont.csv
    Both VAEs, no fusion            joint_latents_nocross/reconstructed_nocross.csv
    With fusion                     joint_latents/reconstructed_joint.csv
    Final synthetic data            diffusion/synthetic_data_full.csv

Per continuous variable: tail mass ratios (with a bootstrap interval of the real data), quantile
errors and tail Wasserstein distances; for the four stages whose rows are the real patients, the tail
recall (do the extreme patients stay extreme, and how far are they pulled toward the middle). Per stage,
the tail mass error sums the ratios up in one number. For the ordinal columns of the final table: the share of the
lowest and highest level. Time-of-day columns are skipped (circular, no tails).

Privacy: the saved scores never hold a real minimum or maximum; real quantiles are kept only from
p1 to p99 (the QQ plots).

Writes diffusion/tail_scores.json (read by the HTML report) and diffusion/tail_report.html (the
same section, as a page of its own), and prints the tables. Alone, also on an experiment made before
this step existed:

    python -m deepsynth.evaluation.tails --config <run config> --experiment experiments/<folder>
"""

import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from deepsynth.config import Config
from deepsynth.evaluation.fidelity import load_synthetic, load_typed_real
from deepsynth.experiment import Experiment, run_from_command_line
from deepsynth.preprocessing.build_dataset import load_raw_continuous
from deepsynth.preprocessing.decode_dataset import inverse_quantile

SIDES = ("upper", "lower")
EXTREMES = ("lowest", "highest")   # the two extreme levels of an ordinal column
QQ_GRID = np.round(np.linspace(0.01, 0.99, 99), 2)   # QQ plots: real quantiles from p1 to p99 only (privacy)
TAIL_GRID_POINTS = 101             # quantile levels averaged by the tail Wasserstein distance
TAIL_ERROR_FLOOR = 0.05            # added to a ratio before its log (tail_ratio_error): a ratio of 0 stays finite

# Each stage: its label, the Experiment attribute naming its table, and the step that writes the table.
TAIL_STAGES = [
    ("Preprocessing (real, clipped)", "dataset_csv", "build_dataset"),
    ("Continuous VAE", "vae_cont_reconstructed", "check_continuous_vae"),
    ("Both VAEs, no fusion", "baseline_reconstructed", "check_baseline"),
    ("With fusion", "joint_reconstructed", "check_fusion"),
    ("Final synthetic data", "synthetic_csv", "decode_synthetic"),
]

# The stages whose rows are the real patients, in the same order (reconstructions of the real data, and the clipped
# real data itself): tail recall compares each patient with itself. The final synthetic table has no such pairing.
PAIRED_STAGES = tuple(label for label, attribute, _ in TAIL_STAGES if attribute != "synthetic_csv")

Ratio = dict[str, float | list[float] | bool | None]   # {"ratio": ..., "ci": [low, high], "inside": ...}
Recall = dict[str, float | int | None]                 # {"recall": ..., "shrinkage": ..., "patients": ...}


# ---------------------------------------------------------------------------
# Metrics of one variable
# ---------------------------------------------------------------------------


def _check_values(values: np.ndarray, name: str) -> None:
    """Refuse an empty or non-finite array.

    Args:
        values (np.ndarray): The values of one variable.
        name (str): What they are, for the message.

    Raises:
        ValueError: If there is no value, or a value is NaN or infinite.
    """
    if values.size == 0:
        raise ValueError(f"{name}: no value")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name}: missing or infinite values must be removed first")


def _check_level(level: float, side: str) -> None:
    """Refuse a tail level outside (0, 0.5) or an unknown side.

    Args:
        level (float): The tail level, e.g. 0.01.
        side (str): "upper" or "lower".

    Raises:
        ValueError: If the level or the side is invalid.
    """
    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}, got {side!r}")
    if not 0 < level < 0.5:
        raise ValueError(f"the tail level must be between 0 and 0.5, got {level}")


def _tolerance(real: np.ndarray, threshold: float) -> float:
    """How far a value must pass the tail threshold to count as beyond it.

    Decoded values are not always bit-identical to the real ones: build_dataset fits the normal score on
    float32 values while the real values are read as float64, so a real 0.3 can come back as 0.30000001.
    Without a tolerance, a synthetic copy of a value tied at the threshold would count as beyond it.
    Two terms:
        1e-5 x std(real)        rounding small next to the column's spread;
        1e-6 x |threshold|      float32 rounding grows with the size of the value (machine epsilon
                                1.19e-7, IEEE 754), which the first term misses for a column with a large
                                mean and a small spread (values near 2000, std 3).
    Both are far below any real difference between patients.

    Args:
        real (np.ndarray): The real values (no missing value).
        threshold (float): The tail threshold, a quantile of the real values.

    Returns:
        float: The tolerance, >= 0 (only the second term for a constant column).
    """
    return 1e-5 * float(np.std(real)) + 1e-6 * abs(float(threshold))


def _beyond(values: np.ndarray, threshold: float, side: str, tol: float) -> np.ndarray:
    """Which values are beyond a threshold, on one side, by more than a tolerance.

    Args:
        values (np.ndarray): The values.
        threshold (float): The threshold.
        side (str): "upper" (above threshold + tol) or "lower" (below threshold - tol).
        tol (float): The tolerance (see _tolerance), the same for the real and the synthetic values.

    Returns:
        np.ndarray: One boolean per value.
    """
    return values > threshold + tol if side == "upper" else values < threshold - tol


def beyond_real_tail(values: np.ndarray, level: float, side: str) -> np.ndarray:
    """Which values are beyond the tail threshold of their own observed values (the rule of tail_mass_ratio).

    The threshold is the quantile of the level among the finite values, with the tolerance of _tolerance.
    A missing value (NaN) is never beyond.

    Args:
        values (np.ndarray): The values of one variable, NaN = missing.
        level (float): The tail level, e.g. 0.05.
        side (str): "upper" or "lower".

    Returns:
        np.ndarray: One boolean per value (all False when no value is observed).

    Raises:
        ValueError: If the level or side is invalid.
    """
    _check_level(level, side)
    values = np.asarray(values, dtype=np.float64)
    observed = np.isfinite(values)
    if not observed.any():
        return np.zeros(values.shape, dtype=bool)
    real = values[observed]
    threshold = np.quantile(real, 1 - level if side == "upper" else level)
    out = np.zeros(values.shape, dtype=bool)
    out[observed] = _beyond(real, threshold, side, _tolerance(real, threshold))
    return out


def real_tail_share(real: np.ndarray, level: float, side: str) -> float:
    """The share of real values beyond the real quantile of a tail level.

    With ties it can be below the level: if p99 = 41 and 1.5 % of the patients have exactly 41,
    fewer than 1 % are above 41.

    Args:
        real (np.ndarray): The real values (no missing value).
        level (float): The tail level, e.g. 0.01 for the top or bottom 1 %.
        side (str): "upper" or "lower".

    Returns:
        float: The share, 0 when the whole tail sits on one value.

    Raises:
        ValueError: If the array is empty or not finite, or the level or side is invalid.
    """
    _check_values(real, "real")
    _check_level(level, side)
    threshold = np.quantile(real, 1 - level if side == "upper" else level)
    return float(np.mean(_beyond(real, threshold, side, _tolerance(real, threshold))))


def tail_mass_ratio(real: np.ndarray, synth: np.ndarray, level: float, side: str) -> float | None:
    """The synthetic share beyond the real tail threshold, divided by the real share.

    upper: share(s > Q_r(1 - level)) / share(r > Q_r(1 - level)); lower: the same below Q_r(level).
    "Beyond" means by more than a tolerance (see _tolerance), the same for both sides.
    1 = same tail mass, < 1 = thin tail, > 1 = heavy tail.

    Args:
        real (np.ndarray): The real values (no missing value).
        synth (np.ndarray): The synthetic values (no missing value).
        level (float): The tail level, e.g. 0.01.
        side (str): "upper" or "lower".

    Returns:
        float | None: The ratio, None when no real value is beyond the threshold (the whole tail is ties).

    Raises:
        ValueError: If an array is empty or not finite, or the level or side is invalid.
    """
    _check_values(synth, "synthetic")
    real_share = real_tail_share(real, level, side)
    if real_share == 0:
        return None
    threshold = np.quantile(real, 1 - level if side == "upper" else level)
    return float(np.mean(_beyond(synth, threshold, side, _tolerance(real, threshold)))) / real_share


def bootstrap_ratio_interval(real: np.ndarray, n: int, level: float, side: str, n_boot: int,
                             rng: np.random.Generator) -> list[float] | None:
    """The 95 % interval of the tail mass ratio of n values drawn from the real data.

    This is what a perfect generator would give with n rows. The number of values beyond the
    threshold in a sample of n real values drawn with replacement is Binomial(n, real share): it is
    drawn directly, which is exactly the bootstrap and much faster.

    Args:
        real (np.ndarray): The real values (no missing value).
        n (int): The number of synthetic values.
        level (float): The tail level, e.g. 0.01.
        side (str): "upper" or "lower".
        n_boot (int): The number of bootstrap samples.
        rng (np.random.Generator): The random numbers.

    Returns:
        list[float] | None: [2.5th percentile, 97.5th percentile] of the bootstrap ratios, None when
            the ratio is undefined (see tail_mass_ratio).

    Raises:
        ValueError: If n or n_boot is below 1, the array is empty or not finite, or the level or side is invalid.
    """
    if n < 1 or n_boot < 1:
        raise ValueError(f"n and n_boot must be at least 1, got {n} and {n_boot}")
    real_share = real_tail_share(real, level, side)
    if real_share == 0:
        return None
    ratios = rng.binomial(n, real_share, size=n_boot) / n / real_share
    low, high = np.percentile(ratios, [2.5, 97.5])
    return [float(low), float(high)]


def quantile_errors(real: np.ndarray, synth: np.ndarray, quantiles: list[float]) -> dict[str, float | None]:
    """The signed distance between synthetic and real quantiles, in real interquartile ranges.

    (Q_s(q) - Q_r(q)) / IQR(r). On the upper side a negative error is a tail too short; on the lower
    side a positive error is.

    Args:
        real (np.ndarray): The real values (no missing value).
        synth (np.ndarray): The synthetic values (no missing value).
        quantiles (list[float]): The quantile levels, e.g. [0.01, 0.99].

    Returns:
        dict[str, float | None]: Level (as text, e.g. "0.01") -> error; None for every level when the
            real IQR is 0 (e.g. most patients at 0).

    Raises:
        ValueError: If an array is empty or not finite.
    """
    _check_values(real, "real")
    _check_values(synth, "synthetic")
    q25, q75 = np.quantile(real, [0.25, 0.75])
    iqr = q75 - q25
    if iqr == 0:
        return {f"{q:g}": None for q in quantiles}
    return {f"{q:g}": float((np.quantile(synth, q) - np.quantile(real, q)) / iqr) for q in quantiles}


def tail_wasserstein(real: np.ndarray, synth: np.ndarray, cut: float, side: str) -> float | None:
    """The Wasserstein-1 distance between the outer tails, in real standard deviations.

    The mean of |Q_s(u) - Q_r(u)| over u in [1 - cut, 1] (upper) or [0, cut] (lower), on a fixed grid,
    divided by std(r). Defined even when no synthetic value is beyond the real tail threshold.

    Args:
        real (np.ndarray): The real values (no missing value).
        synth (np.ndarray): The synthetic values (no missing value).
        cut (float): The share of each side compared, e.g. 0.05.
        side (str): "upper" or "lower".

    Returns:
        float | None: The distance, None when the real values are all the same (std 0).

    Raises:
        ValueError: If an array is empty or not finite, or the cut or side is invalid.
    """
    _check_values(real, "real")
    _check_values(synth, "synthetic")
    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}, got {side!r}")
    if not 0 < cut <= 0.5:
        raise ValueError(f"cut must be in (0, 0.5], got {cut}")
    std = float(np.std(real))
    if std == 0:
        return None
    grid = np.linspace(1 - cut, 1, TAIL_GRID_POINTS) if side == "upper" else np.linspace(0, cut, TAIL_GRID_POINTS)
    return float(np.mean(np.abs(np.quantile(synth, grid) - np.quantile(real, grid))) / std)


def tail_recall(real: np.ndarray, reconstructed: np.ndarray, level: float, side: str) -> Recall:
    """Do the real patients beyond a tail threshold stay beyond it after a reconstruction?

    The two arrays are the same patients in the same order. The threshold and its tolerance are those of
    tail_mass_ratio (the real quantile of the level, see _tolerance). Over the real patients beyond it whose two
    values are both present:
        recall    = share whose reconstructed value is also beyond the threshold (1 = all stay extreme);
        shrinkage = median of (reconstructed - real) / std(real), signed so that a negative value means pulled
                    toward the middle on both sides (0 = not moved).
    A patient whose reconstructed value is missing is left out: that comes from the missing-value prediction,
    not from the tails.

    Args:
        real (np.ndarray): The real values, NaN = missing.
        reconstructed (np.ndarray): The reconstructed values of the same patients, NaN = missing.
        level (float): The tail level, e.g. 0.05.
        side (str): "upper" or "lower".

    Returns:
        Recall: {"recall", "shrinkage", "patients"}: recall and shrinkage are None when no patient is counted
            (patients = 0) or, for the shrinkage, when the real values are all the same.

    Raises:
        ValueError: If the arrays differ in length, the real values have no finite value, or the level or side
            is invalid.
    """
    real = np.asarray(real, dtype=np.float64)
    reconstructed = np.asarray(reconstructed, dtype=np.float64)
    if real.shape != reconstructed.shape:
        raise ValueError(f"real and reconstructed differ in length: {real.shape} vs {reconstructed.shape}")
    observed = real[np.isfinite(real)]
    _check_values(observed, "real")
    _check_level(level, side)
    threshold = np.quantile(observed, 1 - level if side == "upper" else level)
    tol = _tolerance(observed, threshold)
    present = np.isfinite(real) & np.isfinite(reconstructed)
    extreme = present & _beyond(np.where(present, real, threshold), threshold, side, tol)
    patients = int(extreme.sum())
    if patients == 0:
        return {"recall": None, "shrinkage": None, "patients": 0}
    recall = float(np.mean(_beyond(reconstructed[extreme], threshold, side, tol)))
    std = float(np.std(observed))
    move = (reconstructed[extreme] - real[extreme]) * (1 if side == "upper" else -1)   # < 0 = toward the middle
    shrinkage = None if std == 0 else float(np.median(move) / std)
    return {"recall": recall, "shrinkage": shrinkage, "patients": patients}


def tail_ratio_error(ratio: float | None) -> float | None:
    """How far a tail mass ratio is from 1, on a log scale: |log((ratio + f) / (1 + f))|, f = TAIL_ERROR_FLOOR.

    0 at ratio 1; half and twice the real tail mass are about equally bad (0.65 and 0.67); the floor keeps a ratio
    of 0 (no extreme value at all) finite (3.0).

    Args:
        ratio (float | None): A tail mass ratio (see tail_mass_ratio); None = undefined.

    Returns:
        float | None: The error, None for an undefined ratio.

    Raises:
        ValueError: If the ratio is negative or not finite.
    """
    if ratio is None:
        return None
    if not np.isfinite(ratio) or ratio < 0:
        raise ValueError(f"a tail mass ratio is finite and >= 0, got {ratio}")
    return float(abs(np.log((ratio + TAIL_ERROR_FLOOR) / (1 + TAIL_ERROR_FLOOR))))


def tail_mass_error(real: pd.DataFrame, synthetic: pd.DataFrame, levels: list[float]) -> float | None:
    """One number for the tails of a table: the mean tail_ratio_error over variables, both sides and the levels.

    0 = every tail has the real mass; it grows when tails are too thin or too heavy. Undefined ratios (a real tail
    made only of ties) are left out. Meant as a selection score (lower is better).

    Args:
        real (pd.DataFrame): The real values, one column per continuous variable (NaN = missing).
        synthetic (pd.DataFrame): The synthetic values, the same columns (NaN = missing).
        levels (list[float]): The tail levels, e.g. [0.05].

    Returns:
        float | None: The error, None if no ratio is defined.

    Raises:
        ValueError: If synthetic lacks a column of real, a column has no value, or a level is invalid.
    """
    missing = [c for c in real.columns if c not in synthetic.columns]
    if missing:
        raise ValueError(f"the synthetic table lacks the columns {missing[:10]}")
    errors = [tail_ratio_error(tail_mass_ratio(_values(real[c], f"real, column '{c}'"),
                                               _values(synthetic[c], f"synthetic, column '{c}'"), level, side))
              for c in real.columns for side in SIDES for level in levels]
    return _mean(errors)


def _ratio_entry(ratio: float | None, ci: list[float] | None) -> Ratio:
    """A ratio with its bootstrap interval, and whether it is inside it.

    Args:
        ratio (float | None): The ratio (None: undefined).
        ci (list[float] | None): Its interval (None: undefined).

    Returns:
        Ratio: {"ratio", "ci", "inside"}; inside is None when the ratio is undefined.
    """
    inside = None if ratio is None or ci is None else bool(ci[0] <= ratio <= ci[1])
    return {"ratio": ratio, "ci": ci, "inside": inside}


def score_variable(real: np.ndarray, synth: np.ndarray, settings: Config, rng_key: tuple[int, ...]) -> dict:
    """Every tail metric of one continuous variable.

    Args:
        real (np.ndarray): The real values (no missing value).
        synth (np.ndarray): The synthetic values (no missing value).
        settings (Config): The tails section of the config (levels, quantiles, tail_wasserstein_cut,
            bootstrap, seed).
        rng_key (tuple[int, ...]): Identifies the variable in the seed of its bootstrap, so that the
            interval does not depend on the order in which the variables are scored.

    Returns:
        dict: real_n, real_iqr_over_std (the real middle-50% range in standard deviations, None if std
            is 0), synthetic_n, tail_mass (side -> level -> Ratio), thin_tailed (the ratio at the
            smallest level is below its interval on either side), quantile_error (level -> error) and
            tail_wasserstein (side -> distance).

    Raises:
        ValueError: If an array is empty or not finite.
    """
    rng = np.random.default_rng([settings.seed, *rng_key, len(synth)])
    std = float(np.std(real))
    iqr = float(np.subtract(*np.quantile(real, [0.75, 0.25])))
    tail_mass = {side: {f"{level:g}": _ratio_entry(
        tail_mass_ratio(real, synth, level, side),
        bootstrap_ratio_interval(real, len(synth), level, side, settings.bootstrap, rng))
        for level in settings.levels} for side in SIDES}
    smallest = f"{min(settings.levels):g}"
    thin = any(tail_mass[side][smallest]["inside"] is False
               and tail_mass[side][smallest]["ratio"] < tail_mass[side][smallest]["ci"][0] for side in SIDES)
    return {
        "real_n": int(len(real)),
        "real_iqr_over_std": None if std == 0 else iqr / std,   # about 1.35 for a normal variable
        "synthetic_n": int(len(synth)),
        "tail_mass": tail_mass,
        "thin_tailed": thin,
        "quantile_error": quantile_errors(real, synth, settings.quantiles),
        "tail_wasserstein": {side: tail_wasserstein(real, synth, settings.tail_wasserstein_cut, side) for side in SIDES},
    }


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------


def _mean(values: list[float | None]) -> float | None:
    """The mean of the defined values.

    Args:
        values (list[float | None]): The values (None: undefined, left out).

    Returns:
        float | None: The mean, None if no value is defined.
    """
    defined = [v for v in values if v is not None]
    return float(np.mean(defined)) if defined else None


def _median(values: list[float | None]) -> float | None:
    """The median of the defined values.

    Args:
        values (list[float | None]): The values (None: undefined, left out).

    Returns:
        float | None: The median, None if no value is defined.
    """
    defined = [v for v in values if v is not None]
    return float(np.median(defined)) if defined else None


def summarize_stage(variables: dict[str, dict], settings: Config) -> dict:
    """The summary scores of one stage, over its variables.

    The distances are summarized by their median: a variable with almost no spread in the middle 50 %
    of its real values can have a quantile error of 100 real IQRs, which would dominate a mean.

    Args:
        variables (dict[str, dict]): Variable -> its metrics (see score_variable).
        settings (Config): The tails section of the config.

    Returns:
        dict: mean_ratio, share_inside and undefined (side -> level), thin_tailed (count),
            median_abs_quantile_error (level -> median |error|), median_tail_wasserstein (side -> median),
            tail_mass_error (mean tail_ratio_error over variables, sides and levels) and, for a stage whose
            variables have a tail recall (PAIRED_STAGES), mean_recall and median_shrinkage (side -> level).
    """
    scores = list(variables.values())

    def per_side_level(fn) -> dict[str, dict[str, float | int | None]]:
        return {side: {f"{level:g}": fn([v["tail_mass"][side][f"{level:g}"] for v in scores])
                       for level in settings.levels} for side in SIDES}

    def recall_per_side_level(fn, key: str) -> dict[str, dict[str, float | None]]:
        return {side: {f"{level:g}": fn([v["recall"][side][f"{level:g}"][key] for v in scores])
                       for level in settings.levels} for side in SIDES}

    paired = {}
    if scores and all("recall" in v for v in scores):
        paired = {"mean_recall": recall_per_side_level(_mean, "recall"),
                  "median_shrinkage": recall_per_side_level(_median, "shrinkage")}
    return {
        **paired,
        "tail_mass_error": _mean([tail_ratio_error(v["tail_mass"][side][f"{level:g}"]["ratio"])
                                  for v in scores for side in SIDES for level in settings.levels]),
        "mean_ratio": per_side_level(lambda rs: _mean([r["ratio"] for r in rs])),
        "share_inside": per_side_level(lambda rs: _mean([float(r["inside"]) if r["inside"] is not None else None
                                                         for r in rs])),
        "undefined": per_side_level(lambda rs: sum(r["ratio"] is None for r in rs)),
        "thin_tailed": sum(v["thin_tailed"] for v in scores),
        "median_abs_quantile_error": {f"{q:g}": _median([None if v["quantile_error"][f"{q:g}"] is None
                                                         else abs(v["quantile_error"][f"{q:g}"]) for v in scores])
                                      for q in settings.quantiles},
        "median_tail_wasserstein": {side: _median([v["tail_wasserstein"][side] for v in scores]) for side in SIDES},
    }


def worst_variables(variables: dict[str, dict], settings: Config) -> list[str]:
    """The variables with the lowest tail mass ratio at the smallest level, either side, worst first.

    Args:
        variables (dict[str, dict]): Variable -> its metrics (see score_variable).
        settings (Config): The tails section of the config (levels, worst_n).

    Returns:
        list[str]: At most worst_n variables; those with no defined ratio are left out.
    """
    smallest = f"{min(settings.levels):g}"
    keyed = []
    for name, v in variables.items():
        ratios = [v["tail_mass"][side][smallest]["ratio"] for side in SIDES]
        defined = [r for r in ratios if r is not None]
        if defined:
            keyed.append((min(defined), name))
    return [name for _, name in sorted(keyed)[:settings.worst_n]]


def qq_points(real: np.ndarray, synth: np.ndarray) -> dict[str, list[float]]:
    """The real and synthetic quantiles on the grid p1 ... p99 (never further out: privacy).

    Args:
        real (np.ndarray): The real values (no missing value).
        synth (np.ndarray): The synthetic values (no missing value).

    Returns:
        dict[str, list[float]]: "real" and "synthetic", one quantile per level of QQ_GRID.
    """
    return {"real": [float(x) for x in np.quantile(real, QQ_GRID)],
            "synthetic": [float(x) for x in np.quantile(synth, QQ_GRID)]}


# ---------------------------------------------------------------------------
# Ordinal extremes
# ---------------------------------------------------------------------------


def ordinal_extremes(real: np.ndarray, synth: np.ndarray, n_boot: int,
                     rng: np.random.Generator) -> dict[str, Ratio]:
    """The synthetic share of the lowest and highest real level, divided by the real share.

    Args:
        real (np.ndarray): The real level codes (no missing value).
        synth (np.ndarray): The synthetic level codes (no missing value).
        n_boot (int): The number of bootstrap samples.
        rng (np.random.Generator): The random numbers.

    Returns:
        dict[str, Ratio]: "lowest" and "highest" -> {"ratio", "ci", "inside"}.

    Raises:
        ValueError: If an array is empty or not finite, or n_boot is below 1.
    """
    _check_values(real, "real")
    _check_values(synth, "synthetic")
    if n_boot < 1:
        raise ValueError(f"n_boot must be at least 1, got {n_boot}")
    out = {}
    for extreme, level in zip(EXTREMES, (real.min(), real.max())):
        real_share = float(np.mean(real == level))
        ratio = float(np.mean(synth == level)) / real_share
        draws = rng.binomial(len(synth), real_share, size=n_boot) / len(synth) / real_share
        low, high = np.percentile(draws, [2.5, 97.5])
        out[extreme] = _ratio_entry(ratio, [float(low), float(high)])
    return out


def score_ordinals(real: pd.DataFrame, synth: pd.DataFrame, settings: Config) -> dict:
    """The extreme-level ratios of every ordinal column, and their summary.

    Args:
        real (pd.DataFrame): The real level codes, one column per ordinal variable (NaN = missing).
        synth (pd.DataFrame): The synthetic level codes, same columns (NaN = missing).
        settings (Config): The tails section of the config (bootstrap, seed).

    Returns:
        dict: columns (count), mean_ratio (extreme -> mean), outside (extreme -> count outside the
            interval) and variables (column -> extreme -> Ratio).

    Raises:
        ValueError: If a column has no value in one of the tables (the message names it).
    """
    variables = {}
    for index, col in enumerate(real.columns):
        r = _values(real[col], f"real data, column '{col}'")
        s = _values(synth[col], f"synthetic data, column '{col}'")
        rng = np.random.default_rng([settings.seed, 1, index, len(s)])
        variables[col] = ordinal_extremes(r, s, settings.bootstrap, rng)
    return {
        "columns": len(variables),
        "mean_ratio": {e: _mean([v[e]["ratio"] for v in variables.values()]) for e in EXTREMES},
        "outside": {e: sum(v[e]["inside"] is False for v in variables.values()) for e in EXTREMES},
        "variables": variables,
    }


# ---------------------------------------------------------------------------
# All stages
# ---------------------------------------------------------------------------


def _values(column: pd.Series, name: str) -> np.ndarray:
    """The non-missing values of a column, as floats.

    Args:
        column (pd.Series): The column.
        name (str): What it is (table and column), for the message.

    Returns:
        np.ndarray: The values.

    Raises:
        ValueError: If the column has no value.
    """
    values = pd.to_numeric(column, errors="coerce").to_numpy(dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError(f"{name}: no value (every value is missing)")
    return values


def add_recall(variables: dict[str, dict], raw: pd.DataFrame, table: pd.DataFrame, table_name: str,
               settings: Config) -> None:
    """Add the tail recall of every variable of a stage whose rows are the real patients, in place.

    Row i of the stage table is row i of the real data (the processed table and its reconstructions keep the
    patient order of build_dataset; check_same_patients checks that order for the real data).

    Args:
        variables (dict[str, dict]): Variable -> its metrics (see score_variable); each gets "recall"
            (side -> level -> Recall, see tail_recall).
        raw (pd.DataFrame): The real continuous values, unclipped, one row per patient.
        table (pd.DataFrame): The stage's continuous values, one row per patient, same order.
        table_name (str): The table, for the message.
        settings (Config): The tails section of the config (levels).

    Raises:
        ValueError: If the table does not have one row per real patient.
    """
    if len(table) != len(raw):
        raise ValueError(f"{table_name} has {len(table)} rows, the real data {len(raw)}: its rows must be the real "
                         f"patients in the same order to measure the tail recall")
    for c, metrics in variables.items():
        real = pd.to_numeric(raw[c], errors="coerce").to_numpy(dtype=np.float64)
        rec = pd.to_numeric(table[c], errors="coerce").to_numpy(dtype=np.float64)
        metrics["recall"] = {side: {f"{level:g}": tail_recall(real, rec, level, side) for level in settings.levels}
                             for side in SIDES}


def tail_scores(raw: pd.DataFrame, stages: list[tuple[str, str, pd.DataFrame]], real_ordinal: pd.DataFrame,
                synthetic_ordinal: pd.DataFrame, settings: Config) -> dict:
    """The tail scores of every stage against the unclipped real data (the content of tail_scores.json).

    Args:
        raw (pd.DataFrame): The real continuous values, unclipped, in original units (one column per variable).
        stages (list[tuple[str, str, pd.DataFrame]]): (label, table, its continuous values in original
            units) for each stage, in pipeline order; the last one is the final synthetic table.
        real_ordinal (pd.DataFrame): The real ordinal level codes (NaN = missing).
        synthetic_ordinal (pd.DataFrame): The final synthetic ordinal level codes, same columns.
        settings (Config): The tails section of the config.

    Returns:
        dict: real_rows, settings, stages (stage, table, rows, summary, variables), worst (stage, variables,
            grid, qq) and ordinal (see score_ordinals). The variables of a stage in PAIRED_STAGES also have their
            tail recall (see add_recall).

    Raises:
        ValueError: If a stage table lacks a continuous column, a column has no value, or a stage in
            PAIRED_STAGES does not have one row per real patient (the message names it).
    """
    columns = raw.columns.tolist()
    real = {c: _values(raw[c], f"real data, column '{c}'") for c in columns}
    out_stages = []
    for label, table_name, table in stages:
        missing = [c for c in columns if c not in table.columns]
        if missing:
            raise ValueError(f"{table_name} lacks the continuous columns {missing[:10]}")
        variables = {c: score_variable(real[c], _values(table[c], f"{table_name}, column '{c}'"), settings, (0, i))
                     for i, c in enumerate(columns)}
        if label in PAIRED_STAGES:
            add_recall(variables, raw, table, table_name, settings)
        out_stages.append({"stage": label, "table": table_name, "rows": int(len(table)),
                           "summary": summarize_stage(variables, settings), "variables": variables})

    final_label, final_name, final_table = stages[-1]
    worst = worst_variables(out_stages[-1]["variables"], settings)
    return {
        "real_rows": int(len(raw)),
        "settings": {"levels": list(settings.levels), "quantiles": list(settings.quantiles),
                     "tail_wasserstein_cut": settings.tail_wasserstein_cut, "bootstrap": settings.bootstrap,
                     "worst_n": settings.worst_n, "seed": settings.seed, "lost_ratio": settings.lost_ratio,
                     "stage_drop": settings.stage_drop, "heavy_ratio": settings.heavy_ratio,
                     "large_shift": settings.large_shift},
        "stages": out_stages,
        "worst": {"stage": final_label, "variables": worst, "grid": [float(q) for q in QQ_GRID],
                  "qq": {c: qq_points(real[c], _values(final_table[c], f"{final_name}, column '{c}'")) for c in worst}},
        "ordinal": score_ordinals(real_ordinal, synthetic_ordinal, settings),
    }


# ---------------------------------------------------------------------------
# Tables and sentences (terminal and report)
# ---------------------------------------------------------------------------

def _fmt(x: float | None, fmt: str = ".2f") -> str:
    """A number as text, "n/a" when undefined.

    Args:
        x (float | None): The number.
        fmt (str): Its format.

    Returns:
        str: The text.
    """
    return "n/a" if x is None else format(x, fmt)


def _pct(level: float | str) -> str:
    """A tail level as a percentage, e.g. 0.01 -> "1%", 0.025 -> "2.5%".

    Args:
        level (float | str): The level (a number, or its key, e.g. "0.01").

    Returns:
        str: The percentage.
    """
    return f"{float(level) * 100:g}%"


def ratio_column(side: str, level: float | str) -> str:
    """The name of a tail mass ratio column, e.g. "Top 1%: synthetic ÷ real".

    Args:
        side (str): "upper" or "lower".
        level (float | str): The tail level.

    Returns:
        str: The column name.
    """
    return f"{'Top' if side == 'upper' else 'Bottom'} {_pct(level)}: synthetic ÷ real"


def outer_inner_quantiles(quantiles: list[float]) -> tuple[list[str], list[str]]:
    """The outermost and the innermost quantile on each side, e.g. p1/p99 and p5/p95.

    Args:
        quantiles (list[float]): The quantile levels of the config.

    Returns:
        tuple[list[str], list[str]]: The keys (as in quantile_error) of the outer pair and of the inner pair.
    """
    low = sorted(q for q in quantiles if q < 0.5)
    high = sorted(q for q in quantiles if q >= 0.5)
    outer = ([low[0]] if low else []) + ([high[-1]] if high else [])
    inner = ([low[-1]] if low else []) + ([high[0]] if high else [])
    return [f"{q:g}" for q in outer], [f"{q:g}" for q in inner]


def _pair_name(keys: list[str]) -> str:
    """A pair of quantile keys as text, e.g. ["0.01", "0.99"] -> "p1/p99".

    Args:
        keys (list[str]): The quantile keys.

    Returns:
        str: The text.
    """
    return "/".join(f"p{float(q) * 100:g}" for q in keys)


def stage_columns(scores: dict) -> dict[str, str]:
    """The columns of the per-stage table, each with one line saying how to read it.

    Args:
        scores (dict): The tail scores (see tail_scores).

    Returns:
        dict[str, str]: Column name -> how to read it, in the order of the table.
    """
    settings = scores["settings"]
    smallest = min(settings["levels"])
    n_vars = len(scores["stages"][0]["variables"])
    outer, inner = outer_inner_quantiles(settings["quantiles"])
    columns = {"Rows": "patients in the table"}
    for level in settings["levels"]:
        for side in SIDES:
            columns[ratio_column(side, level)] = "1 = as real · 0 = none · below 1 = too few extremes (mean over variables)"
    columns[f"Within chance, {_pct(smallest)} (% of variables)"] = (
        f"variables whose {_pct(smallest)} ratio is what real data of this size gives · higher is better")
    columns[f"Variables with cut tails (of {n_vars})"] = (
        f"{_pct(smallest)} ratio clearly below what chance gives, top or bottom · lower is better")
    for pair in (outer, inner):
        columns[f"Shift of {_pair_name(pair)}"] = (
            "distance of these quantiles from the real ones, in real middle-50% ranges · 0 = same (median)")
    columns[f"Distance of outer {_pct(settings['tail_wasserstein_cut'])}"] = (
        "how far the whole outer tail is from the real one, in real standard deviations · 0 = same (median)")
    columns["Tail mass error"] = (
        "how far the tail masses are from the real ones (log scale), all variables, sides and levels · 0 = same")
    widest = _pct(max(settings["levels"]))
    columns[f"Extreme patients kept, {widest}"] = (
        f"share of the real patients beyond the real {widest} threshold who stay beyond it · 1 = all · "
        "n/a = rows are not the real patients")
    columns[f"Pull toward the middle, {widest}"] = (
        "median move of those patients, in real standard deviations · 0 = not moved · negative = pulled inward")
    return columns


def stage_table(scores: dict) -> pd.DataFrame:
    """The summary of every stage, one row per stage (shown in the terminal and in the report).

    Args:
        scores (dict): The tail scores (see tail_scores).

    Returns:
        pd.DataFrame: Indexed by stage, the columns of stage_columns.
    """
    settings = scores["settings"]
    smallest = f"{min(settings['levels']):g}"
    outer, inner = outer_inner_quantiles(settings["quantiles"])
    names = list(stage_columns(scores))
    rows = []
    for stage in scores["stages"]:
        s = stage["summary"]
        values = [stage["rows"]]
        values += [s["mean_ratio"][side][f"{level:g}"] for level in settings["levels"] for side in SIDES]
        inside = _mean([s["share_inside"][side][smallest] for side in SIDES])
        values += [None if inside is None else 100 * inside, s["thin_tailed"]]
        values += [_mean([s["median_abs_quantile_error"][q] for q in pair]) for pair in (outer, inner)]
        values.append(_mean(list(s["median_tail_wasserstein"].values())))
        # absent from tail_scores.json files written before these scores existed: n/a
        widest = f"{max(settings['levels']):g}"
        values.append(s.get("tail_mass_error"))
        for key in ("mean_recall", "median_shrinkage"):
            values.append(_mean([s[key][side][widest] for side in SIDES]) if key in s else None)
        rows.append(dict(zip(names, values)))
    return pd.DataFrame(rows, index=[s["stage"] for s in scores["stages"]], columns=names)


def worst_table(scores: dict) -> pd.DataFrame:
    """The worst variables of the final table, one row each.

    Args:
        scores (dict): The tail scores (see tail_scores).

    Returns:
        pd.DataFrame: Indexed by variable; the ratios at the smallest level with their chance range, the
            shifts of the outer quantiles, the distance of each outer tail.
    """
    settings = scores["settings"]
    smallest = f"{min(settings['levels']):g}"
    outer, _ = outer_inner_quantiles(settings["quantiles"])
    cut = _pct(settings["tail_wasserstein_cut"])
    final = scores["stages"][-1]["variables"]
    rows = []
    for name in scores["worst"]["variables"]:
        v = final[name]
        row = {}
        for side in SIDES:
            entry = v["tail_mass"][side][smallest]
            ci = entry["ci"]
            label = "Top" if side == "upper" else "Bottom"
            row[ratio_column(side, smallest)] = _fmt(entry["ratio"])
            row[f"{label} {_pct(smallest)}: chance range"] = "n/a" if ci is None else f"{ci[0]:.2f} to {ci[1]:.2f}"
        for q in outer:
            row[f"Shift of p{float(q) * 100:g}"] = _fmt(v["quantile_error"][q])
        for side in SIDES:
            row[f"Distance of {'top' if side == 'upper' else 'bottom'} {cut}"] = _fmt(v["tail_wasserstein"][side])
        rows.append(row)
    return pd.DataFrame(rows, index=scores["worst"]["variables"])


def _both_sides(summary: dict, level: str) -> float | None:
    """The mean tail mass ratio of a stage at one level, top and bottom together.

    Args:
        summary (dict): The summary of the stage (see summarize_stage).
        level (str): The level key, e.g. "0.05".

    Returns:
        float | None: The mean of the two sides, None if both are undefined.
    """
    return _mean([summary["mean_ratio"][side][level] for side in SIDES])


def findings(scores: dict) -> list[str]:
    """What the numbers say, in a few sentences (shown above the tables).

    Args:
        scores (dict): The tail scores (see tail_scores); its clip_percentiles, if given, are quoted.

    Returns:
        list[str]: The sentences.
    """
    settings = scores["settings"]
    smallest, largest = f"{min(settings['levels']):g}", f"{max(settings['levels']):g}"
    stages = scores["stages"]
    first, final = stages[0], stages[-1]
    n_vars = len(final["variables"])
    clip_percentiles = scores.get("clip_percentiles")
    clip = f" (clip at p{clip_percentiles[0]:g} / p{clip_percentiles[1]:g})" if clip_percentiles else ""
    out = []

    at_start = _both_sides(first["summary"], smallest)
    if at_start is not None and at_start < settings["lost_ratio"]:
        out.append(f"The top and bottom {_pct(smallest)} are already lost at preprocessing{clip}: synthetic ÷ real = "
                   f"{at_start:.2f} in the first row. No later stage can bring them back.")

    ratios = [_both_sides(s["summary"], largest) for s in stages]
    drops = [(prev - cur, i) for i, (prev, cur) in enumerate(zip(ratios, ratios[1:]), start=1)
             if prev is not None and cur is not None]
    if drops:
        drop, i = max(drops)
        if drop >= settings["stage_drop"]:
            out.append(f"The outer {_pct(largest)} is lost mostly at the stage '{stages[i]['stage']}': synthetic ÷ real "
                       f"goes from {ratios[i - 1]:.2f} ('{stages[i - 1]['stage']}') to {ratios[i]:.2f}, about "
                       f"{100 * drop / ratios[i - 1]:.0f}% of the outer-{_pct(largest)} patients lost there.")
        else:
            out.append(f"No stage loses much of the outer {_pct(largest)} (largest drop of synthetic ÷ real: {drop:.2f}).")
    if ratios[-1] is not None and ratios[-1] > settings["heavy_ratio"]:
        out.append(f"The final data has too many extreme patients in the outer {_pct(largest)} "
                   f"(synthetic ÷ real = {ratios[-1]:.2f}).")

    out.append(f"{final['summary']['thin_tailed']} of {n_vars} variables have cut tails in the final data "
               f"(their {_pct(smallest)} ratio is clearly below what chance gives).")

    undefined = max(final["summary"]["undefined"][side][smallest] for side in SIDES)
    if undefined:
        out.append(f"For up to {undefined} variables the {_pct(smallest)} ratio is undefined: their top or bottom "
                   "is all one value (e.g. a scale maximum or 0). They are left out of the averages.")

    large = []   # (|error|, variable, quantile): the largest shift of each variable above the threshold
    for name, v in final["variables"].items():
        errors = [(abs(e), q) for q, e in v["quantile_error"].items() if e is not None]
        if errors and max(errors)[0] > settings["large_shift"]:
            large.append((*max(errors), name))
    if large:
        shown = []
        for _, q, name in sorted(large, reverse=True)[:5]:
            v = final["variables"][name]
            spread = v.get("real_iqr_over_std")
            shown.append(f"{name} ({v['quantile_error'][q]:+.1f} at p{float(q) * 100:g}; real middle-50% range = "
                         f"{_fmt(spread)} standard deviations)")
        out.append(f"Very large shifts (over {settings['large_shift']:g} middle-50% ranges) in the final data: "
                   f"{', '.join(shown)}. For a normal variable the middle-50% range is about 1.35 standard deviations. "
                   "The shift columns use the median over the variables, so they are not driven by these variables.")
    return out


def describe(scores: dict) -> str:
    """The text printed by the step: the sentences, the per-stage table with its legend, the worst
    variables, the ordinal extremes.

    Args:
        scores (dict): The tail scores (see tail_scores).

    Returns:
        str: The text to print.
    """
    columns = stage_columns(scores)
    stages = stage_table(scores)
    # the counts and the share within chance (in %) without decimals, the other numbers with two
    whole = [name for i, name in enumerate(columns) if i == 0 or name.startswith(("Within chance", "Variables with"))]
    shown = pd.DataFrame({c: [_fmt(None if pd.isna(x) else x, ",.0f" if c in whole else ".2f") for x in stages[c]]
                          for c in stages.columns}, index=stages.index)
    lines = [f"=== Extreme values (tails), against the real data before the clip ({scores['real_rows']:,} patients) ==="]
    lines += [f"- {sentence}" for sentence in findings(scores)] + [""]
    lines += [shown.T.to_string(), "", "How to read the rows above:"]
    lines += [f"  {name}: {hint}" for name, hint in columns.items()] + [""]
    worst = worst_table(scores)
    lines += [f"=== {len(worst)} worst variables ({scores['worst']['stage']}) ===",
              worst.to_string() if len(worst) else "(no variable with a defined ratio)", ""]
    o = scores["ordinal"]
    lines.append(f"=== Ordinal extremes ({scores['worst']['stage']}, {o['columns']} ordinal columns) ===")
    if o["columns"]:
        lines.append(f"lowest level: synthetic ÷ real = {_fmt(o['mean_ratio']['lowest'])} (mean), "
                     f"{o['outside']['lowest']} columns outside the chance range; highest level: "
                     f"{_fmt(o['mean_ratio']['highest'])}, {o['outside']['highest']} outside")
    return "\n".join(lines)


def experiment_clip(experiment: Experiment) -> list[float] | None:
    """The preprocessing clip the experiment ran with, from its saved config.yaml.

    Args:
        experiment (Experiment): The experiment folder.

    Returns:
        list[float] | None: [lower, upper] percentiles, None if the saved config does not give them.
    """
    path = experiment.root / "config.yaml"
    if not path.is_file():
        return None
    saved = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    clip = (saved.get("preprocessing") or {}).get("clip_percentiles")
    return [float(x) for x in clip] if isinstance(clip, list) and len(clip) == 2 else None


# ---------------------------------------------------------------------------
# The step
# ---------------------------------------------------------------------------


def check_same_patients(raw: pd.DataFrame, real_csv: str, continuous_cols: list[str], patient_id_name: str) -> None:
    """The raw input gives the patients and continuous columns of the experiment's processed dataset.

    Protects against input files or input settings that changed after the experiment ran.

    Args:
        raw (pd.DataFrame): The raw continuous values (see load_raw_continuous), indexed by patient id.
        real_csv (str): The processed dataset of the experiment (type row first).
        continuous_cols (list[str]): The continuous columns of the experiment (metadata.json).
        patient_id_name (str): The patient-id column of the processed dataset.

    Raises:
        ValueError: If the columns or the patients (ids, in order) differ; the message says what differs.
    """
    if raw.columns.tolist() != continuous_cols:
        extra = [c for c in raw.columns if c not in continuous_cols]
        absent = [c for c in continuous_cols if c not in raw.columns]
        raise ValueError(f"The input files do not give the continuous columns of {real_csv}: "
                         f"not in the experiment {extra[:10]}, not in the input {absent[:10]} (or another order). "
                         "Did the input or input.* settings change since this experiment ran?")
    ids = pd.read_csv(real_csv, usecols=[patient_id_name], dtype=str).iloc[1:][patient_id_name].tolist()
    raw_ids = raw.index.astype(str).tolist()
    if raw_ids != ids:
        raise ValueError(f"The input files give {len(raw_ids)} patients, {real_csv} holds {len(ids)}"
                         f"{' (same number, other ids or order)' if len(raw_ids) == len(ids) else ''}. "
                         "Did the input or input.* settings change since this experiment ran?")


def stage_values(path: str, continuous_cols: list[str], quantile_transformers: dict) -> pd.DataFrame:
    """The continuous columns of a stage table, brought back to original units.

    Args:
        path (str): The table (quantile-transformed values; a type row, if any, is dropped).
        continuous_cols (list[str]): The continuous columns.
        quantile_transformers (dict): The fitted transformers of the experiment, by column.

    Returns:
        pd.DataFrame: One column per continuous variable, in original units (NaN = missing).

    Raises:
        ValueError: If the table lacks a continuous column.
    """
    table = load_synthetic(path, continuous_cols)
    return pd.DataFrame({c: inverse_quantile(pd.to_numeric(table[c], errors="coerce").to_numpy(dtype=np.float64),
                                             quantile_transformers.get(c)) for c in continuous_cols})


def evaluate_tails(cfg: Config, experiment: Experiment) -> None:
    """Measure the extreme values (tails) of every stage against the unclipped real data.

    Prints the tables, saves diffusion/tail_scores.json and writes diffusion/tail_report.html.

    Args:
        cfg (Config): The run config (input, preprocessing.max_missing, tails).
        experiment (Experiment): The experiment folder (reads the processed dataset, metadata.json,
            quantile_transformers.pkl and the stage tables).

    Raises:
        FileNotFoundError: If a table is missing (the message names the step that writes it).
        ValueError: If the input files do not give the patients and columns of the experiment, or a
            column has no value.
    """
    from deepsynth.report.generate import write_tail_page   # the report code is only needed here

    settings = cfg.tails
    tables = [(label, getattr(experiment, attribute), step) for label, attribute, step in TAIL_STAGES]
    for path, step in [(experiment.metadata_json, "build_dataset"),
                       (experiment.quantile_transformers, "build_dataset")] + [(p, s) for _, p, s in tables]:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{path} not found: it is written by the step {step}")

    with open(experiment.metadata_json, encoding="utf-8") as f:
        continuous_cols = json.load(f)["continuous_cols"]
    # The experiment's own file, written by build_dataset (decode_synthetic loads it the same way).
    with open(experiment.quantile_transformers, "rb") as f:
        quantile_transformers = pickle.load(f)

    raw = load_raw_continuous(cfg)
    check_same_patients(raw, experiment.dataset_csv, continuous_cols, cfg.input.patient_id_name)

    stages = []
    for label, path, _ in tables:
        stages.append((label, Path(path).relative_to(experiment.root).as_posix(),
                       stage_values(path, continuous_cols, quantile_transformers)))
        print(f"{label}: {path}")

    real, _, ordinal_cols, _ = load_typed_real(experiment.dataset_csv)
    synthetic = load_synthetic(experiment.synthetic_csv, ordinal_cols, categorical_cols=ordinal_cols)
    scores = tail_scores(raw, stages, real[ordinal_cols], synthetic[ordinal_cols], settings)
    scores["clip_percentiles"] = experiment_clip(experiment)   # quoted by the sentences of the report

    print("\n" + describe(scores))
    with open(experiment.tail_scores, "w", encoding="utf-8") as f:
        json.dump(scores, f, indent=2)
    print(f"\nTail scores saved to {experiment.tail_scores}")
    write_tail_page(scores, experiment.tail_report_html, f"Extreme values (tails): {experiment.root.name}")
    print(f"Tail report written to {experiment.tail_report_html}")


if __name__ == "__main__":
    run_from_command_line(evaluate_tails)
