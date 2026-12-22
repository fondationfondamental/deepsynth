"""How much of each continuous column sits on scikit-learn's +-5.2 bounds? (docs/PREPROCESSING_FIXES_PLAN.md, Fix 1)

A diagnostic, not a pipeline step: it trains nothing and changes no file of the experiment. It only adds
diagnostics/bound_counts.json.

scikit-learn's QuantileTransformer(output_distribution="normal") can send its lowest and highest training
values to Phi^-1(1e-7) = -5.199 and +5.199. On the float32 values of build_dataset this happens for the
lowest level of few-level columns (Likert items, sum scores: often 10-50 % of the rows), for constant and
two-value columns, and for the clipped minimum of some continuous columns (it depends on float rounding).
Per continuous column it reports:

    observed            rows with a value
    distinct            distinct observed values (unclipped)
    low / high          share of observed rows at -5.199 / +5.199 in the experiment's processed dataset
                        (with its clip)
    no clip             share at +-5.199 if the transformer were fitted on the unclipped values
    mid_rank max |z|    the largest |score| the mid-rank normal score would give, on the clipped values

Only counts and shares are printed and saved: no value, no patient id.

    python -m deepsynth.analysis.bound_counts --config <run config> --experiment experiments/<folder>
"""

import json
import os

import numpy as np
import pandas as pd
from scipy.stats import norm

from deepsynth.config import Config
from deepsynth.evaluation.fidelity import load_synthetic
from deepsynth.evaluation.tails import check_same_patients
from deepsynth.experiment import Experiment, run_from_command_line
from deepsynth.preprocessing.build_dataset import clip_continuous, load_raw_continuous
from deepsynth.preprocessing.normal_score import normal_transformer

SKLEARN_BOUND = float(norm.ppf(1 - 1e-7))   # scikit-learn's bound for the normal output: 5.1993...
TOLERANCE = 1e-3                             # a score this close to the bound counts as on it


def bound_shares(scores: np.ndarray) -> tuple[float | None, float | None]:
    """The share of the observed scores at the lower and at the upper scikit-learn bound.

    Args:
        scores (np.ndarray): The scores of one column, shape (n,); NaN = missing.

    Returns:
        tuple[float | None, float | None]: The shares at -5.199 and +5.199 (None without an observed score).
    """
    observed = scores[~np.isnan(scores)]
    if observed.size == 0:
        return None, None
    return (float(np.mean(observed <= -SKLEARN_BOUND + TOLERANCE)),
            float(np.mean(observed >= SKLEARN_BOUND - TOLERANCE)))


def unclipped_bound_share(values: np.ndarray, n_quantiles: int, seed: int) -> float | None:
    """The share at +-5.199 if scikit-learn's transformer were fitted on the unclipped values.

    Args:
        values (np.ndarray): The unclipped values of one column, shape (n,), float32 as in build_dataset
            (scikit-learn's bounds depend on the dtype); NaN = missing.
        n_quantiles (int): preprocessing.quantile_transformer.n_quantiles.
        seed (int): preprocessing.quantile_transformer.seed.

    Returns:
        float | None: The share of observed rows at either bound (None without an observed value).
    """
    observed = values[~np.isnan(values)].reshape(-1, 1)
    if observed.size == 0:
        return None
    scores = normal_transformer("sklearn_quantile", n_quantiles, seed, len(observed)).fit_transform(observed)
    low, high = bound_shares(scores.ravel())
    return low + high


def mid_rank_max(values: np.ndarray) -> float | None:
    """The largest |score| the mid-rank normal score gives to these values.

    Args:
        values (np.ndarray): The (clipped) values of one column, shape (n,); NaN = missing.

    Returns:
        float | None: The largest absolute score (None without an observed value).
    """
    observed = values[~np.isnan(values)].reshape(-1, 1)
    if observed.size == 0:
        return None
    return float(np.max(np.abs(normal_transformer("mid_rank", 2, 0, len(observed)).fit_transform(observed))))


def column_counts(name: str, raw: np.ndarray, clipped: np.ndarray, processed: np.ndarray,
                  n_quantiles: int, seed: int) -> dict[str, object]:
    """The counts of one column.

    Args:
        name (str): The column.
        raw (np.ndarray): Its unclipped values, float32 as in build_dataset (NaN = missing).
        clipped (np.ndarray): Its clipped values, float32.
        processed (np.ndarray): Its scores in the experiment's processed dataset.
        n_quantiles (int): preprocessing.quantile_transformer.n_quantiles.
        seed (int): preprocessing.quantile_transformer.seed.

    Returns:
        dict[str, object]: column, observed, distinct, low, high, no_clip, mid_rank_max (counts and shares).
    """
    low, high = bound_shares(processed)
    observed = raw[~np.isnan(raw)]
    return {"column": name, "observed": int(observed.size), "distinct": int(np.unique(observed).size),
            "low": low, "high": high, "no_clip": unclipped_bound_share(raw, n_quantiles, seed),
            "mid_rank_max": mid_rank_max(clipped)}


def bound_counts_table(raw: pd.DataFrame, processed: pd.DataFrame, clip: tuple[float, float],
                       n_quantiles: int, seed: int) -> list[dict[str, object]]:
    """The counts of every continuous column.

    Args:
        raw (pd.DataFrame): The unclipped values in original units, one column per variable.
        processed (pd.DataFrame): The experiment's processed scores, same columns and rows.
        clip (tuple[float, float]): preprocessing.clip_percentiles.
        n_quantiles (int): preprocessing.quantile_transformer.n_quantiles.
        seed (int): preprocessing.quantile_transformer.seed.

    Returns:
        list[dict[str, object]]: One entry per column (see column_counts).

    Raises:
        ValueError: If the two tables do not have the same columns and number of rows.
    """
    if list(raw.columns) != list(processed.columns) or len(raw) != len(processed):
        raise ValueError(f"raw {raw.shape} and processed {processed.shape} must have the same columns and rows")
    raw_values = raw.to_numpy(dtype=np.float32)              # as build_dataset reads them
    clipped = clip_continuous(raw_values.copy(), *clip)
    scores = processed.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    # float32, as build_dataset: scikit-learn's +-5.2 bounds depend on the dtype (exact comparisons)
    return [column_counts(c, raw_values[:, i], clipped[:, i], scores[:, i], n_quantiles, seed)
            for i, c in enumerate(raw.columns)]


def _pct(x: float | None) -> str:
    """A share as a percentage, or "-".

    Args:
        x (float | None): The share.

    Returns:
        str: E.g. "2.3%".
    """
    return "-" if x is None else f"{100 * x:.1f}%"


def describe(rows: list[dict[str, object]]) -> str:
    """The table printed in the terminal, and a one-line summary.

    Args:
        rows (list[dict[str, object]]): See bound_counts_table.

    Returns:
        str: The text.
    """
    width = max([len("column")] + [len(str(r["column"])) for r in rows])
    lines = [f"{'column':<{width}}  observed  distinct  at -5.2  at +5.2  no clip  mid_rank max |z|"]
    for r in rows:
        best = "-" if r["mid_rank_max"] is None else f"{r['mid_rank_max']:.2f}"
        lines.append(f"{r['column']:<{width}}  {r['observed']:>8}  {r['distinct']:>8}  {_pct(r['low']):>7}  "
                     f"{_pct(r['high']):>7}  {_pct(r['no_clip']):>7}  {best:>16}")
    on_bound = [r["low"] + r["high"] for r in rows if r["low"] is not None]
    if on_bound:
        lines.append(f"\n{len(rows)} continuous columns: {sum(s > 0 for s in on_bound)} have rows at +-5.2; "
                     f"median share at +-5.2 = {_pct(float(np.median(on_bound)))}.")
    return "\n".join(lines)


def bound_counts(cfg: Config, experiment: Experiment) -> None:
    """Print and save the share of each continuous column at scikit-learn's +-5.2 bounds.

    Args:
        cfg (Config): The run config (input, preprocessing).
        experiment (Experiment): The experiment folder (reads processed/dataset.csv and metadata.json).

    Raises:
        FileNotFoundError: If the processed dataset or its metadata is missing (written by build_dataset).
        ValueError: If the input files do not give the patients and columns of the experiment.
    """
    for path in (experiment.dataset_csv, experiment.metadata_json):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{path} not found: it is written by the step build_dataset")
    with open(experiment.metadata_json, encoding="utf-8") as f:
        continuous_cols = json.load(f)["continuous_cols"]
    raw = load_raw_continuous(cfg)
    check_same_patients(raw, experiment.dataset_csv, continuous_cols, cfg.input.patient_id_name)
    processed = load_synthetic(experiment.dataset_csv, continuous_cols)
    pre = cfg.preprocessing
    rows = bound_counts_table(raw.reset_index(drop=True), processed, tuple(pre.clip_percentiles),
                              pre.quantile_transformer.n_quantiles, pre.quantile_transformer.seed)

    print(describe(rows))
    os.makedirs(experiment.diagnostics_dir, exist_ok=True)
    with open(experiment.bound_counts_json, "w", encoding="utf-8") as f:
        json.dump({"bound": SKLEARN_BOUND, "clip_percentiles": list(pre.clip_percentiles),
                   "normal_score_of_experiment": pre.normal_score, "columns": rows}, f, indent=2)
    print(f"\nSaved to {experiment.bound_counts_json}")


if __name__ == "__main__":
    run_from_command_line(bound_counts)
