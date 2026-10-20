"""scripts/vae_cat/run_training.py

Train a cat/ord TabVAE on preprocessed tabular data, run it N times with
different seeds, evaluate each run, and select the best one based on a
composite score.

Numeric columns are disabled in this script (continuous_cols = []); only
categorical and ordinal features are encoded. Auxiliary conditioning heads
supervise the latent mean to encode the --cond_cols variables geometrically.

Pipeline:
    CSV  →  load_preprocessed_data()
         →  train_vae()  (repeated final_runs times with seeds first_seed, first_seed + 1, ...)
         →  evaluate_model()
         →  encode_dataset_and_save()
         →  select best run by composite score among beta_ok runs
         →  exp/vae_cat/latents/latents_run<k>.npy

Output files:
    exp/vae_cat/run_metrics.csv   Per-run metrics + config.
    exp/vae_cat/train_config.json       Column lists (cat_cols, ord_cols) for decoding.
    exp/vae_cat/latents/*.npy           Latent vectors for each run.
"""
import argparse
import json
import os
import sys
import numpy as np
import pandas as pd
import torch
import re
from io import StringIO

from vae_tabular import encode_dataset_and_save, train_vae
from phased_search import evaluate_model
from scripts.utils.score_config import parse_score
from scripts.utils.training_config import parse_training


def parse_args():
    parser = argparse.ArgumentParser(description="What this script does")
    parser.add_argument(
        "--processed_csv",
        type=str,
        required=True,
        help="Path to the preprocessed CSV file with two-row header",
    )
    parser.add_argument(
        "--best_config",
        type=str,
        required=True,
        help="file of best configuration found by hyperparameter search (JSON)",
    )
    parser.add_argument(
        "--results_csv",
        type=str,
        required=True ,
        help="CSV file to save per-run metrics and config",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory to save trained model and related files",
    )
    parser.add_argument(
        "--cond_cols",
        nargs="*",
        default=[],
        help="Columns used as auxiliary conditioning heads (same list as the "
        "diffusion conditioning). Only columns typed 'cat' are used.",
    )
    parser.add_argument(
        "--aux_weight",
        type=float,
        required=True,
        help="Weight of the conditioning-heads loss in the VAE loss (0 = ignored)",
    )
    parser.add_argument(
        "--training",
        type=str,
        required=True,
        help="JSON object: the fixed training settings (learning rate, patience, ...), "
        "see scripts/utils/training_config.py",
    )
    parser.add_argument(
        "--score",
        type=str,
        required=True,
        help="JSON object: the settings of the VAE score (weights, ...), "
        "see scripts/utils/score_config.py",
    )
    args = parser.parse_args()
    args.training = parse_training(args.training, parser, "categorical")
    args.score = parse_score(args.score, parser)
    return args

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


# ---------------------------------------------------------------------------
# Dataset preparation
# ---------------------------------------------------------------------------

args = parse_args()

df_processed, metadata = load_preprocessed_data(args.processed_csv)

# Continuous columns are disabled for this experiment (kept as an empty list).
# To re-enable them, uncomment the first assignment.

# continuous_cols = metadata[metadata == "continue"].index.tolist()
continuous_cols = []
cat_cols = metadata[metadata == "cat"].index.tolist()
ord_cols = metadata[metadata == "ord"].index.tolist()

# Remove the patient identifier from every feature group so it is never
# passed as a training feature
continuous_cols = [col for col in continuous_cols if col != "usubjid"]
cat_cols = [col for col in cat_cols if col != "usubjid"]
ord_cols = [col for col in ord_cols if col != "usubjid"]

# Build numpy arrays for each feature type
X_num = (
    df_processed[continuous_cols].to_numpy(dtype=np.float32)
    if continuous_cols
    else np.empty((len(df_processed), 0), dtype=np.float32)
)
X_cat = (
    df_processed[cat_cols].to_numpy(dtype=np.int64)
    if cat_cols
    else np.empty((len(df_processed), 0), dtype=np.int64)
)
X_ord = (
    df_processed[ord_cols].to_numpy(dtype=np.int64)
    if ord_cols
    else np.empty((len(df_processed), 0), dtype=np.int64)
)

# ---------------------------------------------------------------------------
# Cardinality helpers
# ---------------------------------------------------------------------------


def get_cardinalities(X):
    """Compute the number of unique categories for each column in X.

    Missing values are encoded as -1 and excluded from the count.

    Args:
        X (np.ndarray): Integer array of shape (n_samples, n_features).

    Returns:
        list[int]: Cardinality for each column. Empty list if X has no columns.
    """
    if X.shape[1] == 0:
        return []
    return [
        int(np.max(X[:, col][X[:, col] != -1]) + 1) if np.any(X[:, col] != -1) else 0
        for col in range(X.shape[1])
    ]


# Cardinalities are required by the embedding layers inside the VAE
cat_cardinalities = get_cardinalities(X_cat)
ord_cardinalities = get_cardinalities(X_ord)

# Auxiliary conditioning: the columns given with --cond_cols (same list as the
# diffusion conditioning). Aux heads supervise the latent to encode them
# geometrically. Only columns typed "cat" can be used here.
COND_COLS = list(args.cond_cols)
_not_cat = [c for c in COND_COLS if c not in cat_cols]
if _not_cat:
    print(
        f"WARNING: --cond_cols not used for the auxiliary heads "
        f"(not typed 'cat' in the input): {_not_cat}"
    )
cond_cat_indices = [cat_cols.index(c) for c in COND_COLS if c in cat_cols]
cond_cardinalities_aux = [cat_cardinalities[i] for i in cond_cat_indices]
print(f"Auxiliary conditioning on {len(cond_cat_indices)} of {len(COND_COLS)} cond columns")

print(f"Dataset loaded: {len(df_processed)} patients")
print(f"Continuous variables: {len(continuous_cols)}")
print(f"Categorical variables: {len(cat_cols)}")
print(f"Ordinal variables: {len(ord_cols)}")


def set_seed(seed):
    """Set random seeds for NumPy, PyTorch CPU, and all CUDA devices.

    Args:
        seed (int): Seed value.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Hyperparameter configuration
# ---------------------------------------------------------------------------

# The best configuration found by the hyperparameter search (required).
with open(args.best_config, "r") as f:
    best_cfg = json.load(f)
print(f"Configuration loaded from {args.best_config}: {best_cfg}")
training = args.training

# ---------------------------------------------------------------------------
# Multi-run training loop
# ---------------------------------------------------------------------------

metrics_rows = []
os.makedirs(args.output_dir, exist_ok=True)
for run_idx in range(training["final_runs"]):
    seed = training["first_seed"] + run_idx
    set_seed(seed)

    class OutputCapture:
        """Tee stdout to both the terminal and an in-memory buffer.

        This allows us to let training progress messages appear while also
        being able to extract the final beta value from training log lines.
        """

        def __init__(self):
            self.original_stdout = sys.stdout
            self.captured_output = StringIO()

        def write(self, text):
            self.original_stdout.write(text)
            self.original_stdout.flush()
            self.captured_output.write(text)

        def flush(self):
            self.original_stdout.flush()
            self.captured_output.flush()

    output_capture = OutputCapture()
    sys.stdout = output_capture

    try:
        # Train the VAE for this run; the model is returned for evaluation
        model = train_vae(
            X_cat=X_cat,
            X_ord=X_ord,
            cat_cardinalities=cat_cardinalities,
            ord_cardinalities=ord_cardinalities,
            cond_cat_indices=cond_cat_indices,
            cond_cardinalities_aux=cond_cardinalities_aux,
            aux_weight=args.aux_weight,
            out_prefix=f"{args.output_dir}/vae_run{run_idx + 1}",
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
            emb_dim=best_cfg["emb_dim"],
            corr_ssim_weight=best_cfg["corr_ssim_weight"],
            learning_rate=training["learning_rate"],
            weight_decay=training["weight_decay"],
            grad_clip=training["grad_clip"],
            mask_weight=training["mask_weight"],
            ssim_mask_threshold=training["ssim_mask_threshold"],
            ssim_alpha=training["ssim_alpha"],
            ssim_min_batch=training["ssim_min_batch"],
        )
    finally:
        # Always restore stdout even if training raises an exception
        sys.stdout = output_capture.original_stdout

    # ------------------------------------------------------------------
    # Parse the final beta value from the captured training logs.
    # ------------------------------------------------------------------
    beta_final = None
    output_lines = output_capture.captured_output.getvalue().split("\n")
    for line in reversed(output_lines):
        if "beta=" in line and "Epoch" in line:
            match = re.search(r"beta=(\d+\.\d+)", line)
            if match:
                beta_final = float(match.group(1))
                break

    # ------------------------------------------------------------------
    # Model evaluation
    # Compute a composite quality score + diagnostic metrics
    # (KLD, latent variance, independence, dead dimensions, …).
    # ------------------------------------------------------------------

    metrics = evaluate_model(
        model=model,
        X_num=X_num,
        X_cat=X_cat,
        X_ord=X_ord,
        cat_cardinalities=cat_cardinalities,
        ord_cardinalities=ord_cardinalities,
        batch_size=best_cfg["batch_size"],
        target_kld=best_cfg["target_kld"],
        device="cuda" if torch.cuda.is_available() else "cpu",
        training=training,
        score=args.score,
    )

    # ------------------------------------------------------------------
    # Save the latent representations
    # ------------------------------------------------------------------

    out_file = f"{args.output_dir}/latents/latents_run{run_idx + 1}.npy"
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    encode_dataset_and_save(
        model=model,
        X_cat=X_cat,
        X_ord=X_ord,
        out_file=out_file,
    )

    # ----------------------------------------------------------------------
    # beta validity check
    # A well-converged run should have beta strictly between 0 and beta_max.
    # ----------------------------------------------------------------------

    beta_ok = True
    if beta_final is not None:
        if beta_final <= training["beta_valid_min"] or beta_final >= best_cfg["beta_max"]:
            beta_ok = False
            print(f"Run {run_idx + 1}: beta={beta_final:.6f} HORS LIMITES - exclusion")
        else:
            print(f"Run {run_idx + 1}: beta={beta_final:.6f} OK")
    else:
        print(f"Run {run_idx + 1}: beta inconnu")

    metrics_rows.append(
        {
            "run": run_idx + 1,
            "seed": seed,
            "latents_file": out_file,
            "beta_final": beta_final,
            "beta_ok": beta_ok,
            **best_cfg,
            **metrics,
        }
    )


os.makedirs(args.output_dir, exist_ok=True)
config = {
    "cat_cols": cat_cols,
    "ord_cols": ord_cols,
}
with open(f"{args.output_dir}/train_config.json", "w") as f:
    json.dump(config, f)

metrics_df = pd.DataFrame(metrics_rows)
metrics_df.to_csv(args.results_csv, index=False)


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
    print(f"Beta final: {best_run['beta_final']:.6f}")
    print(f"KLD: {best_run['kld_mean']:.4f}")
    print(f"Latent variance: {best_run['latent_var']:.4f}")
    print(f"Latent independence: {best_run['latent_indep']:.4f}")
    print(f"Dead dims: {int(best_run['dead_dims'])}")

    excluded_runs = metrics_df[metrics_df["beta_ok"] == False]
    if len(excluded_runs) > 0:
        print(f"\n EXCLUDED RUNS (beta out of bounds):")
        for _, run in excluded_runs.iterrows():
            print(f"   Run {run['run']}: beta={run['beta_final']:.6f}")

print("\n" + "=" * 60)
