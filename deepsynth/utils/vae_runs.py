"""deepsynth/utils/vae_runs.py

The one place where the pipeline decides which VAE run to use.

The training step (vae_cat/train.py, vae_continue/train.py) trains each VAE several times (one "run" per seed) and writes a
metrics CSV with one row per run (columns: run, seed, latents_file, beta_ok,
score, ...). Every stage that needs a VAE (encoding the latents, training the
fusion, decoding) calls select_best_run() on that CSV, so they all get the same
run: the lowest `score` among the runs whose beta controller converged (beta_ok).
Each run is a different network with its own latent space, so latents of one
run must always be decoded with the checkpoint of the same run.
"""

import os

import pandas as pd


def select_best_run(metrics_csv):
    """Return (run number, latents file) of the best run in a run-metrics CSV.

    Raises:
        FileNotFoundError: if the CSV does not exist.
        ValueError: if no run has beta_ok == True.
    """
    if not os.path.exists(metrics_csv):
        raise FileNotFoundError(f"Metrics CSV not found: {metrics_csv}")
    df = pd.read_csv(metrics_csv)
    valid = df[df["beta_ok"] == True]
    if len(valid) == 0:
        raise ValueError(f"No valid run (beta_ok) in {metrics_csv}")
    best = valid.loc[valid["score"].idxmin()]
    return int(best["run"]), best["latents_file"]


def recorded_beta(beta: float) -> float:
    """The final beta of a training as the pipeline records and checks it: rounded to 5 decimals.

    5 decimals is the precision of the epoch lines in the log (beta=0.03078). This rounded value is
    compared with the beta limits (beta_ok) and written to the metrics CSVs (see SCIENCE_NOTES.md §16).

    Args:
        beta (float): The beta of the last epoch, as returned by train_vae.

    Returns:
        float: beta rounded to 5 decimals.
    """
    return float(f"{beta:.5f}")


def checkpoint_of(run, model_dir):
    """Path of the checkpoint of a run: <model_dir>/vae_run<run>_vae.pth (must exist)."""
    path = os.path.join(model_dir, f"vae_run{run}_vae.pth")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return path
