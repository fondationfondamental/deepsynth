"""deepsynth/diffusion/conditions.py

Extract conditioning variables (social table) from the preprocessed CSV
and save them aligned with the joint latents for conditional diffusion training.

The extracted matrix is row-aligned with `latents_joint.npy`: row i of cond.npy
corresponds to row i of latents_joint.npy (both follow the order of data rows
in the preprocessed CSV, which is the same order used by VAE training).

Outputs:
    cond.npy                : (N, n_cond) int64 — categorical/ordinal indices
                              with -1 (missing) remapped to a dedicated token.
    cond_cardinalities.json : {"columns": [...], "cardinalities": [...]}
                              Cardinalities exclude the missing-token offset.

Usage:
    python -m deepsynth.diffusion.conditions \
        --processed_csv <run folder>/processed/dataset.csv \
        --out_npy <run folder>/diffusion/cond.npy --cond_cols sex arm
"""

import json
import os

import numpy as np
import pandas as pd

from deepsynth.config import Config
from deepsynth.experiment import Experiment, run_from_command_line

def load_preprocessed(csv_path):
    """Load a preprocessed CSV that uses the first two rows as header and type metadata.

    The file format has: row 0 = column names, row 1 = type tags ("cat", "ord",
    "continue"), rows 2+ = data. This function returns the data rows with the
    correct column names and the type metadata as a separate Series.

    Args:
        csv_path (str): Path to the preprocessed CSV file.

    Returns:
        tuple:
            df_data (pd.DataFrame): Data rows with column names set.
            metadata_row (pd.Series): Type tag per column, indexed by column name.
    """
    df = pd.read_csv(
        csv_path, header=None, sep=",", low_memory=False, encoding="utf-8-sig"
    )
    column_names = df.iloc[0].astype(str).str.strip()
    metadata_row = df.iloc[1].astype(str).str.strip()
    metadata_row.index = column_names
    df_data = df.iloc[2:].copy()
    df_data.columns = column_names
    return df_data, metadata_row


def extract_conditions(csv_path, cond_cols):
    """Extract and encode conditioning columns from the preprocessed CSV.

    Reads the requested columns, converts them to integer indices, and remaps
    the missing-value sentinel (-1 or NaN) to a dedicated "missing token"
    placed at index = cardinality, consistent with the embedding convention
    used in the multi-conditional diffusion backbone.

    Args:
        csv_path (str)      : Path to the preprocessed CSV file.
        cond_cols (list[str]): Names of conditioning columns to extract.

    Returns:
        tuple:
            cond (np.ndarray)       : Integer conditioning matrix of shape (N, n_cond),
                                      where missing values are encoded as cardinality[j].
            cardinalities (list[int]): Number of valid categories per column,
                                       excluding the missing token.

    Raises:
        ValueError: If any requested column is absent from the CSV.
        ValueError: If a column contains no valid (non-missing) values.
    """
    df_data, metadata = load_preprocessed(csv_path)
    missing = [c for c in cond_cols if c not in df_data.columns]
    if missing:
        raise ValueError(f"Columns missing from CSV: {missing}")

    raw = df_data[cond_cols].apply(pd.to_numeric, errors="coerce").to_numpy()
    # Any negative value is treated as a missing-value sentinel (NaN, -1, -5,
    # -9, -99, etc. all collapse to the same -1 marker below). Real category
    # codes are assumed to be non-negative (0-indexed).
    missing_mask = np.isnan(raw) | (raw < 0)
    raw = np.where(missing_mask, -1, raw).astype(np.int64)

    n_cond = raw.shape[1]
    cardinalities = []
    cond = np.zeros_like(raw)
    for j in range(n_cond):
        col = raw[:, j]
        valid = col[col != -1]
        if valid.size == 0:
            raise ValueError(f"Column {cond_cols[j]} has no valid values")
        card = int(valid.max()) + 1  # assume 0..max indexing (matches VAE convention)
        cardinalities.append(card)
        # Remap -1 (missing) to `card` (dedicated missing token); valid values unchanged
        cond[:, j] = np.where(col == -1, card, col)

        # Fail fast here rather than deep inside embedding lookup during training.
        col_encoded = cond[:, j]
        if col_encoded.min() < 0 or col_encoded.max() > card:
            raise ValueError(
                f"Column {cond_cols[j]!r} has encoded values outside [0, {card}] "
                f"after missing-value remapping: min={col_encoded.min()}, "
                f"max={col_encoded.max()}. Check for un-handled missing-value "
                f"sentinels (e.g. -5, -9, 999) in the source CSV."
            )

    return cond, cardinalities


def prepare_conditions(cfg: Config, experiment: Experiment) -> None:
    """Extract the conditioning columns of the diffusion model from the processed dataset.

    The columns are encoded as integer arrays with a dedicated missing token and saved row-aligned
    with the joint latents: row i of cond.npy corresponds to row i of latents_joint.npy.

    Args:
        cfg (Config): The run config (conditioning.columns).
        experiment (Experiment): The experiment folder (writes diffusion/cond.npy and cond_cardinalities.json).
    """
    processed_csv = experiment.dataset_csv
    out_npy = experiment.cond_npy
    cond_cols = list(cfg.conditioning.columns)

    os.makedirs(os.path.dirname(out_npy), exist_ok=True)

    cond, cardinalities = extract_conditions(processed_csv, cond_cols)
    np.save(out_npy, cond)

    cfg = {
        "columns": cond_cols,
        "cardinalities": cardinalities,
        "n_rows": int(cond.shape[0]),
        "n_cond": int(cond.shape[1]),
        "source_csv": processed_csv,
        "missing_token_per_col": cardinalities,  # value used for missing in each col
    }
    cfg_path = os.path.splitext(out_npy)[0] + "_cardinalities.json"
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    print(f"[prepare_conditions] saved {out_npy} shape={cond.shape}")
    print(
        f"[prepare_conditions] cardinalities: {dict(zip(cond_cols, cardinalities))}"
    )
    print(f"[prepare_conditions] config: {cfg_path}")


if __name__ == "__main__":
    run_from_command_line(prepare_conditions)
