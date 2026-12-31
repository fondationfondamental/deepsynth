"""deepsynth/vae_continue/train.py

Train the continuous TabVAE on the processed data several times (one seed each),
evaluate every run, and save its latents.

Only numeric (continuous) features are used here; categorical and ordinal columns
are set to empty. The decoder is a per-feature Gaussian mixture.

    train_continuous_vae(...)    the step (cfg, experiment), called by run_pipeline.py
    run alone: python -m deepsynth.vae_continue.train --config <config> --experiment <experiment folder>

Steps:
    CSV  ->  load_preprocessed_data()
         ->  train_vae()  (repeated final_runs times with seeds first_seed, first_seed + 1, ...)
         ->  evaluate_model()
         ->  encode_dataset_and_save()
         ->  print the best run (score, among the runs whose beta converged)

Output files (in output_dir, and results_csv):
    run_metrics.csv                  per-run metrics + config, with the lowest own correlation of the run
                                     (own_correlation.py: how well each column is rebuilt from the patient's latent)
    train_config.json                column lists (continuous_cols, cat_cols, ord_cols)
    latents/latents_run<k>.npy       latent vectors of each run
    vae_run<k>_vae.pth               trained model of each run (and its loss history)
"""

import json
import os
import numpy as np
import pandas as pd
import torch

from deepsynth.vae_continue.model import encode_dataset_and_save, train_vae
from deepsynth.vae_continue.search import evaluate_model
from deepsynth.vae_continue.own_correlation import lowest_own_correlation, own_correlation_table
from deepsynth.utils.vae_runs import recorded_beta
from deepsynth.config import Config, as_dict
from deepsynth.experiment import Experiment, run_from_command_line

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_preprocessed_data(filename):
    """Load and parse a preprocessed CSV file with a two-row header.

    The file format is expected to be:
        Row 0 : column names
        Row 1 : metadata type per column ("continue", "cat" or "ord")
        Row 2+: real data

    Continuous columns -> float32
    Categorical and ordinal columns -> int64
    Unknown / unparseable values become NaN (float).

    Args:
        filename (str): Path to the preprocessed CSV file.

    Returns:
        df_data (pd.DataFrame): Data rows with typed columns.
        metadata_row (pd.Series): Mapping from column name to its type tag.
    """
    df = pd.read_csv(
        filename, header=None, sep=",", low_memory=False, encoding="utf-8-sig"
    )

    column_names = df.iloc[0].astype(str).str.strip()

    metadata_row = df.iloc[1].astype(str).str.strip()
    metadata_row.index = column_names

    df_data = df.iloc[2:].copy()
    df_data.columns = column_names

    for col in df_data.columns:
        metadata_type = metadata_row[col]
        if metadata_type == "continue":
            df_data[col] = pd.to_numeric(df_data[col], errors="coerce").astype(
                np.float32
            )
        elif metadata_type in ["cat", "ord"]:
            df_data[col] = pd.to_numeric(df_data[col], errors="coerce").astype(np.int64)

    return df_data, metadata_row


def set_seed(seed):
    """Set random seeds for NumPy, PyTorch CPU, and all CUDA devices.

    Args:
        seed (int): Seed value.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _lowest_column(table: pd.DataFrame, kind: str) -> str:
    """The column with the lowest own correlation of one kind (printed with it).

    Args:
        table (pd.DataFrame): From own_correlation_table.
        kind (str): "mean" or "draw".

    Returns:
        str: The column name, or "none" if no column has a correlation.
    """
    values = table[kind].dropna()
    return str(values.idxmin()) if len(values) else "none"


def train_continuous_vae(cfg: Config, experiment: Experiment) -> None:
    """Train the continuous VAE several times (one seed each) with the best searched settings.

    Args:
        cfg (Config): The run config (vae.continuous_training, vae.continuous_score).
        experiment (Experiment): The experiment folder (reads the processed dataset and the search result,
            writes the checkpoints, the latents, train_config.json and run_metrics.csv).
    """
    processed_csv = experiment.dataset_csv
    best_config = experiment.vae_cont_best_config
    results_csv = experiment.vae_cont_metrics
    output_dir = experiment.vae_cont_models
    training = as_dict(cfg.vae.continuous_training)
    score = as_dict(cfg.vae.continuous_score)
    # ---------------------------------------------------------------------------
    # Dataset preparation
    # ---------------------------------------------------------------------------

    df_processed, metadata = load_preprocessed_data(processed_csv)

    # Continuous columns are disabled for this experiment (kept as an empty list).
    # To re-enable them, uncomment the first assignment.

    continuous_cols = metadata[metadata == "continue"].index.tolist()
    # continuous_cols = []
    # cat_cols = metadata[metadata == "cat"].index.tolist()
    # ord_cols = metadata[metadata == "ord"].index.tolist()

    cat_cols = []
    ord_cols = []

    # Build numpy arrays for each feature type
    X_num = (
        df_processed[continuous_cols].to_numpy(dtype=np.float32)
        if continuous_cols
        else np.empty((len(df_processed), 0), dtype=np.float32)
    )
    print(f"Dataset loaded: {len(df_processed)} patients")
    print(f"Continuous variables: {len(continuous_cols)}")
    print(f"Categorical variables: {len(cat_cols)}")
    print(f"Ordinal variables: {len(ord_cols)}")




    # ---------------------------------------------------------------------------
    # Hyperparameter configuration
    # ---------------------------------------------------------------------------

    # The best configuration found by the hyperparameter search (required).
    with open(best_config, "r") as f:
        best_cfg = json.load(f)
    print(f"Configuration loaded from {best_config}: {best_cfg}")

    # ---------------------------------------------------------------------------
    # Multi-run training loop
    # ---------------------------------------------------------------------------

    metrics_rows = []
    os.makedirs(output_dir, exist_ok=True)
    for run_idx in range(training["final_runs"]):
        seed = training["first_seed"] + run_idx
        set_seed(seed)

        (
            model,
            best_epoch,
            best_val_loss,
            beta,
            beta_ok,
            best_rec_num,
            best_rec_cat,
            best_rec_ord,
        ) = train_vae(
            X_num=X_num,
            out_prefix=f"{output_dir}/vae_run{run_idx + 1}",
            batch_size=best_cfg["batch_size"],
            epochs=best_cfg["epochs"],
            z_dim=best_cfg["z_dim"],
            val_ratio=training["val_ratio"],
            patience=training["patience"],
            beta_init=training["beta_init"],
            beta_min=training["beta_min"],
            beta_max=best_cfg["beta_max"],
            target_kld=best_cfg["target_kld"],
            Kp=best_cfg["Kp"],
            Ki=best_cfg["Ki"],
            hidden_dim=best_cfg["hidden_dim"],
            corr_ssim_weight=best_cfg["corr_ssim_weight"],
            n_gmm_components=training["gmm_components"],
            learning_rate=training["learning_rate"],
            weight_decay=training["weight_decay"],
            grad_clip=training["grad_clip"],
            mask_weight=training["mask_weight"],
            ssim_mask_threshold=training["ssim_mask_threshold"],
            ssim_alpha=training["ssim_alpha"],
            ssim_min_batch=training["ssim_min_batch"],
            mean_anchor_weight=training["mean_anchor_weight"],
            gumbel_tau=training["gumbel_tau"],
            quantile_loss_weight=training["quantile_loss_weight"],
            quantile_tail_share=training["quantile_tail_share"],
            quantile_tail_boost=training["quantile_tail_boost"],
            missing_head_input=training["missing_head_input"],
            min_component_std=training["min_component_std"],
            reconstruction_average=training["reconstruction_average"],
        )
        beta_final = recorded_beta(beta)

        # ------------------------------------------------------------------
        # Model evaluation
        # Compute a composite quality score + diagnostic metrics
        # (KLD, latent variance, independence, dead dimensions, …).
        # ------------------------------------------------------------------

        metrics = evaluate_model(
            model=model,
            X_num=X_num,
            X_cat=None,
            X_ord=None,
            cat_cardinalities=[],
            ord_cardinalities=[],
            batch_size=best_cfg["batch_size"],
            target_kld=best_cfg["target_kld"],
            device="cuda" if torch.cuda.is_available() else "cpu",
            training=training,
            score=score,
            draw_seed=seed,
        )

        # ------------------------------------------------------------------
        # Save the latent representations
        # ------------------------------------------------------------------

        out_file = f"{output_dir}/latents/latents_run{run_idx + 1}.npy"
        os.makedirs(os.path.dirname(out_file), exist_ok=True)
        encode_dataset_and_save(
            model=model,
            X_num=X_num,
            out_file=out_file,
        )

        # How well each column of each real patient is rebuilt from the patient's own latent (saved just above).
        # Its draws use their own generator: the global random state, and so the files above, are unchanged.
        own = own_correlation_table(model, np.load(out_file), pd.DataFrame(X_num, columns=continuous_cols), seed)
        lowest = lowest_own_correlation(own)
        print(f"Run {run_idx + 1}: lowest own correlation: mean {lowest['own_correlation_lowest_mean']:.3f} "
              f"({_lowest_column(own, 'mean')}), draw {lowest['own_correlation_lowest_draw']:.3f} "
              f"({_lowest_column(own, 'draw')})")

        # ----------------------------------------------------------------------
        # beta validity check
        # A well-converged run should have beta strictly between 0 and beta_max.
        # ----------------------------------------------------------------------

        beta_ok = True
        if beta_final is not None:
            if beta_final <= training["beta_valid_min"] or beta_final >= best_cfg["beta_max"]:
                beta_ok = False
                print(f"Run {run_idx + 1}: beta={beta_final:.6f} OUT OF RANGE - excluded")
            else:
                print(f"Run {run_idx + 1}: beta={beta_final:.6f} OK")
        else:
            print(f"Run {run_idx + 1}: beta unknown")

        metrics_rows.append(
            {
                "run": run_idx + 1,
                "seed": seed,
                "latents_file": out_file,
                "beta_final": beta_final,
                "beta_ok": beta_ok,
                "best_rec_num": best_rec_num,
                "best_rec_cat": best_rec_cat,
                "best_rec_ord": best_rec_ord,
                **best_cfg,
                **metrics,
                **lowest,
            }
        )


    os.makedirs(output_dir, exist_ok=True)
    config = {
        "continuous_cols": continuous_cols,
        "cat_cols": cat_cols,
        "ord_cols": ord_cols,
    }
    with open(f"{output_dir}/train_config.json", "w") as f:
        json.dump(config, f)

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(results_csv, index=False)


    # ---------------------------------------------------------------------------
    # Best run selection
    # ---------------------------------------------------------------------------

    print("\n" + "=" * 60)
    print("BEST RUN SELECTION")
    print("=" * 60)

    valid_runs = metrics_df[metrics_df["beta_ok"] == True]

    if len(valid_runs) == 0:
        print("No valid runs found - all runs have beta outside acceptable range")
        print("All runs have beta <= beta_valid_min or beta >= beta_max")
    else:
        print(f"{len(valid_runs)} valid run(s) found out of {len(metrics_df)} total")

        best_run = valid_runs.loc[valid_runs["score"].idxmin()]

        print(f"BEST RUN SELECTED:")
        print(f"Run {best_run['run']} (seed {best_run['seed']})")
        print(f"Score: {best_run['score']:.4f}")
        print(
            f"Beta final: {best_run['beta_final']:.6f}"
            if best_run["beta_final"] is not None
            else "Beta final: N/A (DIP-VAE)"
        )
        print(f"KLD: {best_run['kld_mean']:.4f}")
        print(f"Latent variance: {best_run['latent_var']:.4f}")
        print(f"Latent independence: {best_run['latent_indep']:.4f}")
        print(f"Dead dims: {int(best_run['dead_dims'])}")
        print(f"W1 distance: {best_run['w1_distance']:.4f}")

        excluded_runs = metrics_df[metrics_df["beta_ok"] == False]
        if len(excluded_runs) > 0:
            print(f"\n EXCLUDED RUNS (beta out of bounds):")
            for _, run in excluded_runs.iterrows():
                print(
                    f"   Run {run['run']}: beta={run['beta_final']:.6f}"
                    if run["beta_final"] is not None
                    else f"   Run {run['run']}: beta=N/A (DIP-VAE)"
                )

    print("\n" + "=" * 60)


if __name__ == "__main__":
    run_from_command_line(train_continuous_vae)
