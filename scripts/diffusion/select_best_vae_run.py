import argparse
import json
import os
from typing import Any

import numpy as np
import pandas as pd


def _to_python(value: Any):
    if isinstance(value, (np.integer, np.int64)):
        return int(value)
    if isinstance(value, (np.floating, np.float32, np.float64)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, float) and np.isnan(value):
        return None
    return value


def extract_continuous_variables(processed_csv: str, out_npy: str) -> None:
    """Extract continuous variables from preprocessed CSV and save as .npy.

    Args:
        processed_csv: Path to preprocessed CSV with metadata row.
        out_npy: Output path for the continuous variables array.
    """
    raw = pd.read_csv(
        processed_csv, header=None, sep=",", low_memory=False, encoding="utf-8-sig"
    )

    column_names = raw.iloc[0].astype(str).str.strip()
    metadata = raw.iloc[1].astype(str).str.strip()
    metadata.index = column_names

    df = raw.iloc[2:].copy()
    df.columns = column_names

    # Select continuous columns (excluding usubjid)
    continuous_cols = [
        c for c in metadata[metadata == "continue"].index if c != "usubjid"
    ]

    if not continuous_cols:
        print("[INFO] No continuous variables found in dataset")
        return

    # Convert to numeric and extract as float32 array
    X_continuous = (
        df[continuous_cols]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=np.float32)
    )

    # Save
    os.makedirs(os.path.dirname(out_npy), exist_ok=True)
    np.save(out_npy, X_continuous)
    print(f"[INFO] Extracted {len(continuous_cols)} continuous variables → {out_npy}")
    print(f"       Shape: {X_continuous.shape}, columns: {continuous_cols}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--metrics_csv", default="exp/vae/vae_run_metrics.csv")
    p.add_argument("--out_json", default="exp/diffusion/best_vae_run.json")
    p.add_argument("--score_col", default=None)
    #    p.add_argument(
    #        "--processed_csv",
    #        default="data/AllSZ_processed_test.csv",
    #        help="Preprocessed CSV to extract continuous variables from",
    #    )
    #    p.add_argument(
    #        "--continuous_npy",
    #        default="exp/diffusion/X_continuous.npy",
    #        help="Output path for continuous variables array",
    #    )
    args = p.parse_args()

    metrics = pd.read_csv(args.metrics_csv)
    if metrics.empty:
        raise ValueError(f"No rows found in metrics CSV: {args.metrics_csv}")
    score_col = args.score_col or (
        "score" if "score" in metrics.columns else "score_mean"
    )
    if score_col not in metrics.columns:
        raise ValueError("Metrics CSV must include a 'score' or 'score_mean' column.")

    best_row = metrics.loc[metrics[score_col].idxmin()]
    payload = {k: _to_python(v) for k, v in best_row.to_dict().items()}
    payload["score_col"] = score_col

    # Add checkpoint file path
    run_num = int(payload["run"])
    payload["checkpoint_file"] = f"vae_run{run_num}_vae.pth"

    # Add latents file path
    payload["latents_file"] = f"exp/vae/latents/AllSZ_latents_run{run_num}.npy"

    # Add continuous variables path
    # payload["continuous_npy"] = args.continuous_npy

    out_dir = os.path.dirname(args.out_json)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Saved best VAE run to {args.out_json}")

    # Extract continuous variables
    # extract_continuous_variables(args.processed_csv, args.continuous_npy)


if __name__ == "__main__":
    main()
