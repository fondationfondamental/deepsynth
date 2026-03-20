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


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--metrics_csv", default="exp/vae/vae_run_metrics.csv")
    p.add_argument("--out_json", default="exp/diffusion/best_vae_run.json")
    p.add_argument("--score_col", default=None)
    args = p.parse_args()

    metrics = pd.read_csv(args.metrics_csv)
    if metrics.empty:
        raise ValueError(f"No rows found in metrics CSV: {args.metrics_csv}")
    score_col = args.score_col or ("score" if "score" in metrics.columns else "score_mean")
    if score_col not in metrics.columns:
        raise ValueError("Metrics CSV must include a 'score' or 'score_mean' column.")

    best_row = metrics.loc[metrics[score_col].idxmin()]
    payload = {k: _to_python(v) for k, v in best_row.to_dict().items()}
    payload["score_col"] = score_col
    
    # Add checkpoint file path
    run_num = int(payload["run"])
    payload["checkpoint_file"] = f"exp/vae/vae_model_run{run_num}_vae.pth"

    out_dir = os.path.dirname(args.out_json)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Saved best VAE run to {args.out_json}")


if __name__ == "__main__":
    main()
