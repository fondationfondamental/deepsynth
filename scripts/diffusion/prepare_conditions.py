"""scripts/diffusion/prepare_conditions.py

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
    python scripts/diffusion/prepare_conditions.py \
        --processed_csv data/AllSZ_processed_test2.csv \
        --out_npy exp/diffusion/cond.npy
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

# Extended set of categorical variables for conditioning
DEFAULT_COLS = [
    "maristat",
    "stprof",
    "vie",
    "jobclas",
    "saltyp",
    "dette",
    "jobdur",
    "rad_prisetraitement",
    "ppartpremier_episode",
    "cyclopremier_episode",
    "cyclerap",
    "remisc",
    "saison",
    "rad_tb_anx",
    "rad_tb_subst",
]


def load_preprocessed(csv_path):
    """Load a two-row-header preprocessed CSV (header + type metadata)."""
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
    """Extract integer-coded conditioning columns from the preprocessed CSV.

    Returns:
        cond (np.ndarray): (N, n_cond) int64 with -1 remapped to cardinality
                           (the dedicated "missing" token used by embeddings).
        cardinalities (list[int]): Number of valid categories per column,
                                   excluding the missing token.
    """
    df_data, metadata = load_preprocessed(csv_path)
    missing = [c for c in cond_cols if c not in df_data.columns]
    if missing:
        raise ValueError(f"Columns missing from CSV: {missing}")

    raw = df_data[cond_cols].apply(pd.to_numeric, errors="coerce").to_numpy()
    # NaN -> -1 sentinel
    nan_mask = np.isnan(raw)
    raw = np.where(nan_mask, -1, raw).astype(np.int64)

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

    return cond, cardinalities


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--processed_csv", default="data/AllSZ_processed_test2.csv")
    p.add_argument("--out_npy", default="exp/diffusion/cond.npy")
    p.add_argument(
        "--cond_cols",
        nargs="+",
        default=DEFAULT_COLS,
        help="Conditioning columns to extract from the CSV.",
    )
    args = p.parse_args()

    os.makedirs(os.path.dirname(args.out_npy), exist_ok=True)

    cond, cardinalities = extract_conditions(args.processed_csv, args.cond_cols)
    np.save(args.out_npy, cond)

    cfg = {
        "columns": args.cond_cols,
        "cardinalities": cardinalities,
        "n_rows": int(cond.shape[0]),
        "n_cond": int(cond.shape[1]),
        "source_csv": args.processed_csv,
        "missing_token_per_col": cardinalities,  # value used for missing in each col
    }
    cfg_path = os.path.splitext(args.out_npy)[0] + "_cardinalities.json"
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    print(f"[prepare_conditions] saved {args.out_npy} shape={cond.shape}")
    print(
        f"[prepare_conditions] cardinalities: {dict(zip(args.cond_cols, cardinalities))}"
    )
    print(f"[prepare_conditions] config: {cfg_path}")


if __name__ == "__main__":
    main()
