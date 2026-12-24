"""deepsynth/diffusion/tail_weighting.py

Show the diffusion model the extreme patients more often (diffusion.tail_weighting).

Every loss of the pipeline is an average over the patients, and the outer 5 % of a variable is about 5 % of that
average: little pushes the model to learn the tails. Here each training batch draws its patients with a probability
proportional to a weight that grows with how extreme the patient is:

    e_i = number of continuous variables where patient i is beyond the real p(1 - level) or p(level)
          (+ number of ordinal columns at their lowest or highest observed level, with include_ordinal)
    w_i = 1 + alpha x min(e_i, cap)

Example (alpha 1, cap 3): a typical patient has weight 1; a patient extreme on 2 variables, 3 (drawn 3 times as
often); on 5 variables, 4 (the cap).

The model then learns a distribution where extreme patients are over-represented by exactly these weights: alpha is
calibrated by runs (the tail mass error grows when tails are too heavy as well as too thin). alpha 0 = uniform
batches, the training made before this setting (the former loader is used, unchanged).

The thresholds are those of the tail metrics (deepsynth/evaluation/tails.py, beyond_real_tail). Missing values are
never extreme; time columns are not counted (circular). The extremeness is computed on the processed dataset: its
normal scores keep the order of the values, so the extreme patients are those of the original units.
"""

import json
from collections.abc import Iterator
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from deepsynth.evaluation.fidelity import load_typed_real
from deepsynth.evaluation.tails import SIDES, beyond_real_tail


def patient_extremeness(processed_csv: str, metadata_json: str, level: float, include_ordinal: bool) -> np.ndarray:
    """How many variables each patient is extreme on, in the row order of the processed dataset.

    Args:
        processed_csv (str): processed/dataset.csv (row 0 = types).
        metadata_json (str): processed/metadata.json (continuous_cols and ordinal_cols: time columns excluded).
        level (float): The tail level on each side, e.g. 0.05 (beyond p95 or p5).
        include_ordinal (bool): Also count ordinal columns at their lowest or highest observed level.

    Returns:
        np.ndarray: One count per patient (integers >= 0).

    Raises:
        ValueError: If the level is not in (0, 0.5), or a listed column is not in the processed dataset.
    """
    with open(metadata_json, encoding="utf-8") as f:
        meta = json.load(f)
    real, _, _, _ = load_typed_real(processed_csv)
    continuous = list(meta["continuous_cols"])
    ordinal = list(meta["ordinal_cols"]) if include_ordinal else []
    missing = [c for c in continuous + ordinal if c not in real.columns]
    if missing:
        raise ValueError(f"{processed_csv} lacks the columns {missing[:10]} listed in {metadata_json}")
    counts = np.zeros(len(real), dtype=np.int64)
    for col in continuous:
        values = pd.to_numeric(real[col], errors="coerce").to_numpy(dtype=np.float64)
        counts += np.logical_or(*(beyond_real_tail(values, level, side) for side in SIDES))
    for col in ordinal:
        counts += ordinal_extreme(pd.to_numeric(real[col], errors="coerce").to_numpy(dtype=np.float64))
    return counts


def ordinal_extreme(codes: np.ndarray) -> np.ndarray:
    """Which patients are at the lowest or highest observed level of an ordinal column.

    Args:
        codes (np.ndarray): The level codes, NaN or -1 = missing.

    Returns:
        np.ndarray: One boolean per patient (all False with fewer than 2 observed levels: no extreme).
    """
    codes = np.asarray(codes, dtype=np.float64)
    observed = np.isfinite(codes) & (codes != -1)
    levels = np.unique(codes[observed])
    if len(levels) < 2:
        return np.zeros(codes.shape, dtype=bool)
    return observed & ((codes == levels[0]) | (codes == levels[-1]))


def tail_weights(extremeness: np.ndarray, alpha: float, cap: int) -> np.ndarray:
    """The sampling weight of each patient: 1 + alpha x min(e, cap).

    Args:
        extremeness (np.ndarray): How many variables each patient is extreme on (patient_extremeness).
        alpha (float): diffusion.tail_weighting.alpha, >= 0.
        cap (int): diffusion.tail_weighting.cap, >= 1.

    Returns:
        np.ndarray: One weight per patient, >= 1.

    Raises:
        ValueError: If alpha < 0, cap < 1, or a count is negative.
    """
    extremeness = np.asarray(extremeness)
    if alpha < 0:
        raise ValueError(f"alpha must be >= 0, got {alpha}")
    if cap < 1:
        raise ValueError(f"cap must be >= 1, got {cap}")
    if (extremeness < 0).any():
        raise ValueError("an extremeness count is negative")
    return 1.0 + alpha * np.minimum(extremeness, cap).astype(np.float64)


def describe_weights(extremeness: np.ndarray, weights: np.ndarray, cap: int) -> str:
    """The log lines: how many patients per extremeness, and the share of extreme patients in a batch.

    Counts only, never a value.

    Args:
        extremeness (np.ndarray): The counts (patient_extremeness).
        weights (np.ndarray): The weights (tail_weights).
        cap (int): The cap, the last group ("cap or more").

    Returns:
        str: The lines to print.
    """
    groups = [f"{int((extremeness == k).sum())} at {k}" for k in range(cap)]
    groups.append(f"{int((extremeness >= cap).sum())} at {cap} or more")
    extreme = extremeness > 0
    uniform = float(extreme.mean()) if len(extreme) else 0.0
    weighted = float(weights[extreme].sum() / weights.sum()) if len(weights) else 0.0
    return (f"[tail weighting] patients by number of extreme variables: {', '.join(groups)}\n"
            f"[tail weighting] share of patients extreme on at least one variable: {uniform:.1%} of the patients, "
            f"{weighted:.1%} of the patients drawn in a batch")


def weighted_batches(
    x: torch.Tensor, y: torch.Tensor, weights: np.ndarray, batch_size: int, seed: int
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Endless training batches whose rows are drawn with probability proportional to their weight.

    Rows are drawn with replacement, from a generator of its own (seeded), so the draws do not depend on the other
    random numbers of the training.

    Args:
        x (torch.Tensor): The training rows (latents, and the categorical columns if any).
        y (torch.Tensor): Their conditions (or the dummy target).
        weights (np.ndarray): One weight > 0 per row.
        batch_size (int): Rows per batch.
        seed (int): The seed of the draws (diffusion.seed).

    Yields:
        tuple[torch.Tensor, torch.Tensor]: A batch of x and y.

    Raises:
        ValueError: If the weights do not match the rows, or one is not finite and > 0.
    """
    weights = np.asarray(weights, dtype=np.float64)
    if weights.shape != (x.shape[0],) or y.shape[0] != x.shape[0]:
        raise ValueError(f"{len(weights)} weights for {x.shape[0]} training rows and {y.shape[0]} conditions")
    if not (np.isfinite(weights).all() and (weights > 0).all()):
        raise ValueError("every weight must be finite and > 0")
    probabilities = torch.from_numpy(weights / weights.sum())
    generator = torch.Generator().manual_seed(seed)
    while True:
        rows = torch.multinomial(probabilities, batch_size, replacement=True, generator=generator)
        yield x[rows], y[rows]


def sampling_weights(settings: SimpleNamespace, processed_csv: str, metadata_json: str) -> np.ndarray | None:
    """The sampling weight of each patient for the diffusion training, or None for uniform batches.

    Args:
        settings (SimpleNamespace): diffusion.tail_weighting of the config (alpha, cap, level, include_ordinal).
        processed_csv (str): processed/dataset.csv.
        metadata_json (str): processed/metadata.json.

    Returns:
        np.ndarray | None: One weight per patient (the row order of the processed dataset, which the latents
            follow); None when alpha is 0 (the training made before this setting). The counts are printed.
    """
    if settings.alpha == 0:
        return None
    extremeness = patient_extremeness(processed_csv, metadata_json, settings.level, settings.include_ordinal)
    weights = tail_weights(extremeness, settings.alpha, settings.cap)
    print(describe_weights(extremeness, weights, settings.cap))
    return weights
