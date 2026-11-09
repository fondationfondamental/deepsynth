"""The latent spaces of the two VAEs: which latent dimensions carry information, and which are "dead".

For each VAE, the run every other step uses (select_best_run) is rebuilt from its checkpoint, and all
the real patients are encoded again, in evaluation mode. The encoder gives, for every patient and
every latent dimension, a mean mu and a log-variance logvar. Per dimension:

    KL = 1/2 (mu^2 + sigma^2 - 1 - ln sigma^2), averaged over the patients

(the distance between what the encoder says and the "empty" N(0, 1); the same formula as the VAE
search). A dimension whose KL is below the threshold of the config carries nothing: it is dead. The
threshold is the one the VAE search grades the candidates with (vae.categorical_score.dead_dim_threshold,
vae.continuous_score.dead_dim_threshold), so this check and the search use the same rule.

Why the patients are encoded again: the continuous VAE saves random draws z = mu + sigma * noise, not
mu. On those draws a dead dimension still spreads like N(0, 1) and looks healthy (SCIENCE_NOTES.md §26).

The scores are printed (they are in the step's log) and saved in diffusion/latent_scores.json, which
the HTML report shows. Alone:

    python -m deepsynth.evaluation.latents --config <run config> --experiment experiments/<folder>
"""

import json
import os

import numpy as np
import pandas as pd
import torch

from deepsynth.config import Config
from deepsynth.experiment import Experiment, run_from_command_line
from deepsynth.utils.vae_rebuild import load_state_dict_checked, read_sizes
from deepsynth.utils.vae_runs import checkpoint_of, select_best_run
from deepsynth.vae_cat.model import TabVAE as CategoricalVAE
from deepsynth.vae_cat.train import get_cardinalities, load_preprocessed_data
from deepsynth.vae_continue.model import TabVAE as ContinuousVAE

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def kl_per_dimension(mu: np.ndarray, logvar: np.ndarray) -> np.ndarray:
    """The KL of each latent dimension against N(0, 1), averaged over the patients.

    The same formula as the VAE search (deepsynth/vae_cat/search.py, deepsynth/vae_continue/search.py).

    Args:
        mu (np.ndarray): The means given by the encoder, shape (patients, dimensions).
        logvar (np.ndarray): The log-variances given by the encoder, same shape.

    Returns:
        np.ndarray: One KL per dimension, shape (dimensions,).

    Raises:
        ValueError: If mu and logvar do not have the same 2-D shape, or hold no patient.
    """
    if mu.ndim != 2 or mu.shape != logvar.shape or mu.shape[0] == 0:
        raise ValueError(f"mu and logvar must have the same shape (patients, dimensions): {mu.shape}, {logvar.shape}")
    return (-0.5 * (1 + logvar - mu ** 2 - np.exp(logvar))).mean(axis=0)


def dimension_rows(mu: np.ndarray, logvar: np.ndarray, threshold: float) -> list[dict[str, float | int | bool]]:
    """One row per latent dimension: where the patients sit on it, how sure the encoder is, its KL, dead or not.

    Args:
        mu (np.ndarray): The means given by the encoder, shape (patients, dimensions).
        logvar (np.ndarray): The log-variances given by the encoder, same shape.
        threshold (float): A dimension with a KL below this is dead.

    Returns:
        list[dict[str, float | int | bool]]: For each dimension: dim, mean_mu, spread_mu (standard
            deviation of mu over the patients), mean_sigma, kl, dead.
    """
    kl = kl_per_dimension(mu, logvar)
    sigma = np.exp(0.5 * logvar)
    return [
        {
            "dim": d,
            "mean_mu": float(mu[:, d].mean()),
            "spread_mu": float(mu[:, d].std()),
            "mean_sigma": float(sigma[:, d].mean()),
            "kl": float(kl[d]),
            "dead": bool(kl[d] < threshold),     # "<", as the VAE search counts dead dimensions
        }
        for d in range(mu.shape[1])
    ]


def _required(path: str, step: str) -> str:
    """A file the step needs, which must exist.

    Args:
        path (str): The file.
        step (str): The step that writes it, for the error message.

    Returns:
        str: The same path.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path} not found: it is written by the step {step}")
    return path


def _chosen_model(metrics_csv: str, model_dir: str, step: str) -> tuple[int, dict]:
    """The run every other step uses for a VAE, and its saved weights.

    Args:
        metrics_csv (str): The run_metrics.csv of the VAE.
        model_dir (str): The folder of its checkpoints.
        step (str): The training step, for the error messages.

    Returns:
        tuple[int, dict]: The run number and its state dict.
    """
    run, _ = select_best_run(_required(metrics_csv, step))
    state = torch.load(checkpoint_of(run, model_dir), map_location=DEVICE)
    return run, state


def _training_dead_dims(metrics_csv: str, run: int) -> int:
    """The number of dead dimensions the training recorded for a run (on its validation part only).

    Args:
        metrics_csv (str): The run_metrics.csv of the VAE.
        run (int): The run.

    Returns:
        int: Its dead_dims column.
    """
    metrics = pd.read_csv(metrics_csv)
    return int(metrics.loc[metrics["run"] == run, "dead_dims"].iloc[0])


def encode_categorical(experiment: Experiment) -> tuple[int, np.ndarray, np.ndarray]:
    """Encode all the real patients with the chosen run of the categorical/ordinal VAE.

    The input is built exactly as the training builds it (vae_cat/train.py, encode_dataset_and_save):
    the categorical and ordinal columns, in the order of train_config.json, -1 = missing.

    Args:
        experiment (Experiment): The experiment folder.

    Returns:
        tuple[int, np.ndarray, np.ndarray]: The run, mu and logvar (patients, dimensions).
    """
    run, state = _chosen_model(experiment.vae_cat_metrics, experiment.vae_cat_models, "train_categorical_vae")
    with open(_required(experiment.vae_cat_train_config, "train_categorical_vae"), encoding="utf-8") as f:
        columns = json.load(f)
    df, _ = load_preprocessed_data(_required(experiment.dataset_csv, "build_dataset"))
    x_cat = df[columns["cat_cols"]].to_numpy(dtype=np.int64).reshape(len(df), -1)
    x_ord = df[columns["ord_cols"]].to_numpy(dtype=np.int64).reshape(len(df), -1)

    model = CategoricalVAE(n_num=0, cat_cardinalities=get_cardinalities(x_cat),
                           ord_cardinalities=get_cardinalities(x_ord), **read_sizes(state)).to(DEVICE)
    load_state_dict_checked(model, state)
    model.eval()
    n = len(df)
    with torch.no_grad():
        mu, logvar = model.encode(
            torch.empty((n, 0), device=DEVICE),
            torch.from_numpy(x_cat).to(DEVICE),
            torch.from_numpy(x_ord).to(DEVICE),
            torch.empty((n, 0), device=DEVICE),
            torch.from_numpy((x_cat != -1).astype(np.float32)).to(DEVICE),
            torch.from_numpy((x_ord != -1).astype(np.float32)).to(DEVICE),
        )
    return run, mu.cpu().numpy(), logvar.cpu().numpy()


def encode_continuous(experiment: Experiment) -> tuple[int, np.ndarray, np.ndarray]:
    """Encode all the real patients with the chosen run of the continuous VAE.

    The input is built exactly as the training builds it (vae_continue/train.py, encode_dataset_and_save):
    the continuous columns, in the order of train_config.json, missing = 0 with a presence mask.
    Unlike encode_dataset_and_save, no random draw is made: mu and logvar are returned as they are.

    Args:
        experiment (Experiment): The experiment folder.

    Returns:
        tuple[int, np.ndarray, np.ndarray]: The run, mu and logvar (patients, dimensions).
    """
    run, state = _chosen_model(experiment.vae_cont_metrics, experiment.vae_cont_models, "train_continuous_vae")
    with open(_required(experiment.vae_cont_train_config, "train_continuous_vae"), encoding="utf-8") as f:
        columns = json.load(f)
    df, _ = load_preprocessed_data(_required(experiment.dataset_csv, "build_dataset"))
    x_num = df[columns["continuous_cols"]].to_numpy(dtype=np.float32)
    mask = (~np.isnan(x_num)).astype(np.float32)

    model = ContinuousVAE(n_num=x_num.shape[1], **read_sizes(state, n_num=x_num.shape[1])).to(DEVICE)
    load_state_dict_checked(model, state)
    model.eval()
    with torch.no_grad():
        mu, logvar = model.encode(torch.from_numpy(np.nan_to_num(x_num, nan=0.0)).to(DEVICE),
                                  mask_num=torch.from_numpy(mask).to(DEVICE))
    return run, mu.cpu().numpy(), logvar.cpu().numpy()


def vae_summary(label: str, run: int, mu: np.ndarray, logvar: np.ndarray, threshold: float,
                training_dead_dims: int) -> dict:
    """The latent check of one VAE: counts, and the row of every dimension.

    Args:
        label (str): The name of the VAE, e.g. "Categorical VAE".
        run (int): The run that was checked.
        mu (np.ndarray): The means given by the encoder, shape (patients, dimensions).
        logvar (np.ndarray): The log-variances given by the encoder, same shape.
        threshold (float): A dimension with a KL below this is dead.
        training_dead_dims (int): The dead dimensions the training recorded for this run (validation part).

    Returns:
        dict: vae, run, patients, dimensions, dead_dim_threshold, active_dims, dead_dims,
            training_dead_dims, mean_kl, and rows (one per dimension, see dimension_rows).
    """
    rows = dimension_rows(mu, logvar, threshold)
    dead = sum(r["dead"] for r in rows)
    return {
        "vae": label,
        "run": int(run),
        "patients": int(mu.shape[0]),
        "dimensions": int(mu.shape[1]),
        "dead_dim_threshold": float(threshold),
        "active_dims": len(rows) - dead,
        "dead_dims": dead,
        "training_dead_dims": int(training_dead_dims),
        "mean_kl": float(np.mean([r["kl"] for r in rows])),
        "rows": rows,
    }


def evaluate_latents(cfg: Config, experiment: Experiment) -> None:
    """Check the latent space of each VAE: the KL of every dimension, and how many dimensions are dead.

    The scores are printed (they are in the step's log) and saved in diffusion/latent_scores.json.

    Args:
        cfg (Config): The run config (vae.categorical_score.dead_dim_threshold, vae.continuous_score.dead_dim_threshold).
        experiment (Experiment): The experiment folder (reads the processed dataset, and the metrics,
            train_config.json and chosen checkpoint of each VAE).

    Raises:
        FileNotFoundError: If a file is missing (the message names the step that writes it).
        ValueError: If a checkpoint does not match the rebuilt VAE (see deepsynth/utils/vae_rebuild.py).
    """
    scores_json = experiment.latent_scores
    checks = [
        ("Categorical VAE", encode_categorical, experiment.vae_cat_metrics,
         cfg.vae.categorical_score.dead_dim_threshold),
        ("Continuous VAE", encode_continuous, experiment.vae_cont_metrics,
         cfg.vae.continuous_score.dead_dim_threshold),
    ]

    vaes = []
    for label, encode, metrics_csv, threshold in checks:
        run, mu, logvar = encode(experiment)
        summary = vae_summary(label, run, mu, logvar, threshold, _training_dead_dims(metrics_csv, run))
        vaes.append(summary)
        print(f"\n=== {label}, run {run}: {summary['active_dims']} active / {summary['dimensions']} dimensions, "
              f"{summary['dead_dims']} dead (KL < {threshold:g}) ===")
        print(f"(the training recorded {summary['training_dead_dims']} dead, on its validation part only)")
        table = pd.DataFrame(summary["rows"]).set_index("dim").sort_values("kl", ascending=False)
        print(table.to_string(float_format=lambda x: f"{x:.4f}"))

    with open(scores_json, "w", encoding="utf-8") as f:
        json.dump({"vaes": vaes}, f, indent=2)
    print(f"\nLatent scores saved to {scores_json}")


if __name__ == "__main__":
    run_from_command_line(evaluate_latents)
