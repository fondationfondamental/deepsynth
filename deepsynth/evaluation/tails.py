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
errors and tail Wasserstein distances. For the ordinal columns of the final table: the share of the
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

from deepsynth.config import Config
from deepsynth.evaluation.fidelity import load_synthetic, load_typed_real
from deepsynth.experiment import Experiment, run_from_command_line
from deepsynth.preprocessing.build_dataset import load_raw_continuous
from deepsynth.preprocessing.decode_dataset import inverse_quantile

SIDES = ("upper", "lower")
EXTREMES = ("lowest", "highest")   # the two extreme levels of an ordinal column
QQ_GRID = np.round(np.linspace(0.01, 0.99, 99), 2)   # QQ plots: real quantiles from p1 to p99 only (privacy)
TAIL_GRID_POINTS = 101             # quantile levels averaged by the tail Wasserstein distance

# Each stage: its label, the Experiment attribute naming its table, and the step that writes the table.
TAIL_STAGES = [
    ("Preprocessing (real, clipped)", "dataset_csv", "build_dataset"),
    ("Continuous VAE", "vae_cont_reconstructed", "check_continuous_vae"),
    ("Both VAEs, no fusion", "baseline_reconstructed", "check_baseline"),
    ("With fusion", "joint_reconstructed", "check_fusion"),
    ("Final synthetic data", "synthetic_csv", "decode_synthetic"),
]

Ratio = dict[str, float | list[float] | bool | None]   # {"ratio": ..., "ci": [low, high], "inside": ...}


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


def _beyond(values: np.ndarray, threshold: float, side: str) -> np.ndarray:
    """Which values are beyond a threshold, on one side.

    Args:
        values (np.ndarray): The values.
        threshold (float): The threshold.
        side (str): "upper" (strictly above) or "lower" (strictly below).

    Returns:
        np.ndarray: One boolean per value.
    """
    return values > threshold if side == "upper" else values < threshold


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
    return float(np.mean(_beyond(real, threshold, side)))


def tail_mass_ratio(real: np.ndarray, synth: np.ndarray, level: float, side: str) -> float | None:
    """The synthetic share beyond the real tail threshold, divided by the real share.

    upper: share(s > Q_r(1 - level)) / share(r > Q_r(1 - level)); lower: the same below Q_r(level).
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
    return float(np.mean(_beyond(synth, threshold, side))) / real_share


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
        dict: real_n, synthetic_n, tail_mass (side -> level -> Ratio), thin_tailed (the ratio at the
            smallest level is below its interval on either side), quantile_error (level -> error) and
            tail_wasserstein (side -> distance).

    Raises:
        ValueError: If an array is empty or not finite.
    """
    rng = np.random.default_rng([settings.seed, *rng_key, len(synth)])
    tail_mass = {side: {f"{level:g}": _ratio_entry(
        tail_mass_ratio(real, synth, level, side),
        bootstrap_ratio_interval(real, len(synth), level, side, settings.bootstrap, rng))
        for level in settings.levels} for side in SIDES}
    smallest = f"{min(settings.levels):g}"
    thin = any(tail_mass[side][smallest]["inside"] is False
               and tail_mass[side][smallest]["ratio"] < tail_mass[side][smallest]["ci"][0] for side in SIDES)
    return {
        "real_n": int(len(real)),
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


def summarize_stage(variables: dict[str, dict], settings: Config) -> dict:
    """The summary scores of one stage, over its variables.

    Args:
        variables (dict[str, dict]): Variable -> its metrics (see score_variable).
        settings (Config): The tails section of the config.

    Returns:
        dict: mean_ratio, share_inside and undefined (side -> level), thin_tailed (count),
            mean_abs_quantile_error (level -> mean |error|) and mean_tail_wasserstein (side -> mean).
    """
    scores = list(variables.values())

    def per_side_level(fn) -> dict[str, dict[str, float | int | None]]:
        return {side: {f"{level:g}": fn([v["tail_mass"][side][f"{level:g}"] for v in scores])
                       for level in settings.levels} for side in SIDES}

    return {
        "mean_ratio": per_side_level(lambda rs: _mean([r["ratio"] for r in rs])),
        "share_inside": per_side_level(lambda rs: _mean([float(r["inside"]) if r["inside"] is not None else None
                                                         for r in rs])),
        "undefined": per_side_level(lambda rs: sum(r["ratio"] is None for r in rs)),
        "thin_tailed": sum(v["thin_tailed"] for v in scores),
        "mean_abs_quantile_error": {f"{q:g}": _mean([None if v["quantile_error"][f"{q:g}"] is None
                                                     else abs(v["quantile_error"][f"{q:g}"]) for v in scores])
                                    for q in settings.quantiles},
        "mean_tail_wasserstein": {side: _mean([v["tail_wasserstein"][side] for v in scores]) for side in SIDES},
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
            grid, qq) and ordinal (see score_ordinals).

    Raises:
        ValueError: If a stage table lacks a continuous column, or a column has no value (the message names it).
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
        out_stages.append({"stage": label, "table": table_name, "rows": int(len(table)),
                           "summary": summarize_stage(variables, settings), "variables": variables})

    final_label, final_name, final_table = stages[-1]
    worst = worst_variables(out_stages[-1]["variables"], settings)
    return {
        "real_rows": int(len(raw)),
        "settings": {"levels": list(settings.levels), "quantiles": list(settings.quantiles),
                     "tail_wasserstein_cut": settings.tail_wasserstein_cut, "bootstrap": settings.bootstrap,
                     "worst_n": settings.worst_n, "seed": settings.seed},
        "stages": out_stages,
        "worst": {"stage": final_label, "variables": worst, "grid": [float(q) for q in QQ_GRID],
                  "qq": {c: qq_points(real[c], _values(final_table[c], f"{final_name}, column '{c}'")) for c in worst}},
        "ordinal": score_ordinals(real_ordinal, synthetic_ordinal, settings),
    }


# ---------------------------------------------------------------------------
# Terminal tables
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


def stage_table(scores: dict) -> pd.DataFrame:
    """The summary of every stage, one row per stage (shown in the terminal and in the report).

    Args:
        scores (dict): The tail scores (see tail_scores).

    Returns:
        pd.DataFrame: Indexed by stage; columns: rows, the mean ratio per side and level, the share of
            variables inside their interval and the number of thin-tailed variables, the mean |quantile
            error| of the outer and inner pairs, the mean tail Wasserstein.
    """
    levels = [f"{level:g}" for level in scores["settings"]["levels"]]
    smallest = f"{min(scores['settings']['levels']):g}"
    outer, inner = outer_inner_quantiles(scores["settings"]["quantiles"])
    rows = []
    for stage in scores["stages"]:
        s = stage["summary"]
        row = {"rows": stage["rows"]}
        for level in levels:
            for side in SIDES:
                row[f"{side} {float(level):.0%}"] = s["mean_ratio"][side][level]
        row[f"inside CI {float(smallest):.0%}"] = _mean([s["share_inside"][side][smallest] for side in SIDES])
        row["thin-tailed"] = s["thin_tailed"]
        row["|qerr| " + "/".join(f"p{float(q) * 100:g}" for q in outer)] = _mean(
            [s["mean_abs_quantile_error"][q] for q in outer])
        row["|qerr| " + "/".join(f"p{float(q) * 100:g}" for q in inner)] = _mean(
            [s["mean_abs_quantile_error"][q] for q in inner])
        row["tail W"] = _mean(list(s["mean_tail_wasserstein"].values()))
        rows.append(row)
    return pd.DataFrame(rows, index=[s["stage"] for s in scores["stages"]])


def worst_table(scores: dict) -> pd.DataFrame:
    """The worst variables of the final table, one row each.

    Args:
        scores (dict): The tail scores (see tail_scores).

    Returns:
        pd.DataFrame: Indexed by variable; the ratios at the smallest level with their intervals, the
            quantile errors of the outer pair, the tail Wasserstein of each side.
    """
    smallest = f"{min(scores['settings']['levels']):g}"
    outer, _ = outer_inner_quantiles(scores["settings"]["quantiles"])
    final = scores["stages"][-1]["variables"]
    rows = []
    for name in scores["worst"]["variables"]:
        v = final[name]
        row = {}
        for side in SIDES:
            entry = v["tail_mass"][side][smallest]
            ci = entry["ci"]
            row[f"{side} {float(smallest):.0%}"] = _fmt(entry["ratio"])
            row[f"{side} CI"] = "n/a" if ci is None else f"[{ci[0]:.2f}, {ci[1]:.2f}]"
        for q in outer:
            row[f"qerr p{float(q) * 100:g}"] = _fmt(v["quantile_error"][q])
        for side in SIDES:
            row[f"tail W {side}"] = _fmt(v["tail_wasserstein"][side])
        rows.append(row)
    return pd.DataFrame(rows, index=scores["worst"]["variables"])


def describe(scores: dict) -> str:
    """The tables printed by the step: per stage, the worst variables, the ordinal extremes.

    Args:
        scores (dict): The tail scores (see tail_scores).

    Returns:
        str: The text to print.
    """
    stages = stage_table(scores)
    lines = [f"=== Extreme values (tails), against the unclipped real data ({scores['real_rows']:,} patients) ===",
             "tail mass ratios: 1 = as real, < 1 = thin tails; |qerr| in real IQRs; tail W in real SDs",
             stages.to_string(float_format=lambda x: f"{x:.2f}", na_rep="n/a"), ""]
    worst = worst_table(scores)
    lines += [f"=== {len(worst)} worst variables ({scores['worst']['stage']}) ===",
              worst.to_string() if len(worst) else "(no variable with a defined ratio)", ""]
    o = scores["ordinal"]
    lines.append(f"=== Ordinal extremes ({scores['worst']['stage']}, {o['columns']} ordinal columns) ===")
    if o["columns"]:
        lines.append(f"mean ratio of the lowest level {_fmt(o['mean_ratio']['lowest'])}, "
                     f"of the highest level {_fmt(o['mean_ratio']['highest'])}; outside the interval: "
                     f"{o['outside']['lowest']} (lowest), {o['outside']['highest']} (highest)")
    return "\n".join(lines)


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

    print("\n" + describe(scores))
    with open(experiment.tail_scores, "w", encoding="utf-8") as f:
        json.dump(scores, f, indent=2)
    print(f"\nTail scores saved to {experiment.tail_scores}")
    write_tail_page(scores, experiment.tail_report_html, f"Extreme values (tails): {experiment.root.name}")
    print(f"Tail report written to {experiment.tail_report_html}")


if __name__ == "__main__":
    run_from_command_line(evaluate_tails)
