import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

from scripts.vae.phased_search import evaluate_model, load_dataset
from scripts.vae.vae_tabular import encode_dataset_and_save, train_vae


def _set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_best_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _format_latents_path(template: str, run_idx: int) -> str:
    return template.format(run=run_idx)


def run_training(
    X_num,
    X_cat,
    X_ord,
    cat_cardinalities,
    ord_cardinalities,
    best_cfg,
    out_prefix,
    latents_out,
    metrics_csv,
    runs,
    device,
):
    metrics_rows = []
    for run_idx in range(runs):
        seed = 42 + run_idx
        _set_seed(seed)
        checkpoint_file = f"{out_prefix}_run{run_idx + 1}_vae.pth"
        model = train_vae(
            X_num=X_num,
            X_cat=X_cat,
            X_ord=X_ord,
            cat_cardinalities=cat_cardinalities,
            ord_cardinalities=ord_cardinalities,
            out_prefix=f"{out_prefix}_run{run_idx + 1}",
            batch_size=best_cfg["batch_size"],
            epochs=best_cfg["epochs"],
            z_dim=best_cfg["z_dim"],
            beta_init=best_cfg["beta_init"],
            beta_min=best_cfg["beta_min"],
            beta_max=best_cfg["beta_max"],
            target_kld=best_cfg["target_kld"],
            Kp=best_cfg["Kp"],
            Ki=best_cfg["Ki"],
            emb_dim=best_cfg["emb_dim"],
            hidden_dim=best_cfg["hidden_dim"],
            nhead=best_cfg["nhead"],
            missing_weight=best_cfg.get("missing_weight", 1.0),
            device=device,
        )

        out_file = _format_latents_path(latents_out, run_idx + 1)
        os.makedirs(os.path.dirname(out_file) or ".", exist_ok=True)
        encode_dataset_and_save(
            model=model,
            X_num=X_num,
            X_cat=X_cat,
            X_ord=X_ord,
            out_file=out_file,
            device=device,
        )

        metrics = evaluate_model(
            model=model,
            X_num=X_num,
            X_cat=X_cat,
            X_ord=X_ord,
            cat_cardinalities=cat_cardinalities,
            ord_cardinalities=ord_cardinalities,
            batch_size=best_cfg["batch_size"],
            target_kld=best_cfg["target_kld"],
            device=device,
        )

        metrics_rows.append(
            {
                "run": run_idx + 1,
                "seed": seed,
                "latents_file": out_file,
                "checkpoint_file": checkpoint_file,
                **best_cfg,
                **metrics,
            }
        )

    os.makedirs(os.path.dirname(metrics_csv) or ".", exist_ok=True)
    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(metrics_csv, index=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--processed_csv", default="data/AllSZ_processed_test.csv")
    p.add_argument("--best_config", default="best_vae_config.json")
    p.add_argument("--out_prefix", default="vae_run")
    p.add_argument("--latents_out", default="data/AllSZ_latents_run{run}.npy")
    p.add_argument("--metrics_csv", default="data/AllSZ_run_metrics.csv")
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--device", default=("cuda" if torch.cuda.is_available() else "cpu"))
    args = p.parse_args()

    X_num, X_cat, X_ord, cat_cardinalities, ord_cardinalities = load_dataset(args.processed_csv)

    best_cfg = _load_best_config(args.best_config)
    run_training(
        X_num,
        X_cat,
        X_ord,
        cat_cardinalities,
        ord_cardinalities,
        best_cfg,
        args.out_prefix,
        args.latents_out,
        args.metrics_csv,
        args.runs,
        args.device,
    )


if __name__ == "__main__":
    main()

