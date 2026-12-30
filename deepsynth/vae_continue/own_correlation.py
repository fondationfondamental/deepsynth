"""deepsynth/vae_continue/own_correlation.py

How well the continuous VAE rebuilds each column of each real patient from that patient's own latent.

For each column, the Spearman correlation between the patient's real value and
    mean   the mean of the mixture decoded from the patient's latent;
    draw   one value drawn from that mixture, as the generated table has;
decoded with the real pattern of missing cells, as in training. A column the model neglects has a low correlation:
its decoded values do not follow the patient's real value. Names and correlations only, never a patient's value.

    own_correlation_table(...)    the table (one row per column: mean, draw)
    lowest_own_correlation(...)   its lowest value of each kind, for run_metrics.csv of the final training
    format_own_correlation(...)   the lines printed by check_continuous_vae

The draws use their own generator: the global random state is left untouched, so the files the training and the
check write are unchanged by this measure.
"""

import numpy as np
import pandas as pd
import torch

from deepsynth.vae_continue.model import TabVAE
from deepsynth.vae_continue.search import draw_mixture_values

KINDS = ("mean", "draw")


def own_correlation(real: pd.DataFrame, decoded: pd.DataFrame) -> pd.Series:
    """The Spearman correlation of each column with the same patients' real values.

    Args:
        real (pd.DataFrame): The real scores (NaN = missing).
        decoded (pd.DataFrame): The decoded scores of the same patients, same columns and index.

    Returns:
        pd.Series: One correlation per column (NaN if undefined: fewer than two observed cells, or a constant).
    """
    return pd.Series({c: real[c].corr(decoded[c], method="spearman") for c in real.columns}, dtype=float)


def mixture_means(model: TabVAE, z: torch.Tensor, real: pd.DataFrame) -> pd.DataFrame:
    """The mean of the decoded mixture of every cell, with the real missing-value pattern.

    Args:
        model (TabVAE): The trained continuous VAE.
        z (torch.Tensor): The latents, row i = real patient i.
        real (pd.DataFrame): The real scores (NaN = missing).

    Returns:
        pd.DataFrame: The means, same shape as real (no missing cell).
    """
    pattern = torch.from_numpy(real.notna().to_numpy(np.float32)).to(z.device)
    with torch.no_grad():
        _, pi_logits, mus, *_ = model.decode_from_latent(z, pattern)
        means = (torch.softmax(pi_logits, dim=-1) * mus).sum(-1)
    return pd.DataFrame(means.cpu().numpy(), columns=real.columns)


def mixture_draws(model: TabVAE, z: torch.Tensor, real: pd.DataFrame, seed: int) -> pd.DataFrame:
    """One value drawn from the decoded mixture of every cell, with the real missing-value pattern.

    Args:
        model (TabVAE): The trained continuous VAE.
        z (torch.Tensor): The latents, row i = real patient i.
        real (pd.DataFrame): The real scores (NaN = missing).
        seed (int): Seed of the generator of the draws (the global random state is not used).

    Returns:
        pd.DataFrame: The drawn values, same shape as real (no missing cell).
    """
    pattern = torch.from_numpy(real.notna().to_numpy(np.float32)).to(z.device)
    generator = torch.Generator(device=z.device).manual_seed(seed)
    with torch.no_grad():
        _, pi_logits, mus, log_sigmas, *_ = model.decode_from_latent(z, pattern)
        drawn = draw_mixture_values(pi_logits, mus, log_sigmas, generator)
    return pd.DataFrame(drawn.cpu().numpy(), columns=real.columns)


def own_correlation_table(model: TabVAE, latents: np.ndarray, real: pd.DataFrame, seed: int) -> pd.DataFrame:
    """The own correlation of every column, for the mixture mean and for one draw.

    The model is used in evaluation mode and put back in the mode it was in.

    Args:
        model (TabVAE): The trained continuous VAE.
        latents (np.ndarray): The latents of the real patients, shape (patients, z_dim), row i = real patient i.
        real (pd.DataFrame): The real scores (NaN = missing), one column per column of the model, in its order.
        seed (int): Seed of the draws.

    Returns:
        pd.DataFrame: Index = the columns, columns "mean" and "draw".

    Raises:
        ValueError: If the latents and the real table do not have the same patients, or the real table does not
            have the model's number of columns.
    """
    if latents.ndim != 2 or latents.shape[0] != len(real):
        raise ValueError(f"own correlation: {latents.shape[0] if latents.ndim else 0} latents for "
                         f"{len(real)} real patients; row i of each must be the same patient")
    if real.shape[1] != model.n_num:
        raise ValueError(f"own correlation: the real table has {real.shape[1]} columns, the model {model.n_num}")
    real = real.reset_index(drop=True)
    device = next(model.parameters()).device
    z = torch.from_numpy(latents.astype(np.float32)).to(device)
    was_training = model.training
    model.eval()
    try:
        table = pd.DataFrame({"mean": own_correlation(real, mixture_means(model, z, real)),
                              "draw": own_correlation(real, mixture_draws(model, z, real, seed))})
    finally:
        model.train(was_training)
    return table


def lowest_own_correlation(table: pd.DataFrame) -> dict[str, float]:
    """The lowest own correlation of each kind, over the columns where it is defined.

    Args:
        table (pd.DataFrame): From own_correlation_table.

    Returns:
        dict[str, float]: own_correlation_lowest_mean and own_correlation_lowest_draw (NaN if no column has one).
    """
    return {f"own_correlation_lowest_{kind}": float(table[kind].min()) for kind in KINDS}


def format_own_correlation(table: pd.DataFrame) -> str:
    """The lines printed by check_continuous_vae: one per column, the lowest mean first.

    Args:
        table (pd.DataFrame): From own_correlation_table.

    Returns:
        str: The text (column names and correlations only).
    """
    width = max([len(str(c)) for c in table.index] + [len("column")])
    lines = ["Own correlation: Spearman correlation between each real patient's value and the value decoded from",
             "the same patient's latent (mean of the mixture, and one draw), with the real missing cells.",
             f"  {'column'.ljust(width)}   mean    draw"]
    for column, row in table.sort_values("mean", na_position="first").iterrows():
        cells = "  ".join(f"{row[kind]:6.3f}" if pd.notna(row[kind]) else "   n/a" for kind in KINDS)
        lines.append(f"  {str(column).ljust(width)}  {cells}")
    lowest = lowest_own_correlation(table)
    lines.append("  lowest: " + ", ".join(f"{kind} {lowest[f'own_correlation_lowest_{kind}']:.3f}" for kind in KINDS))
    return "\n".join(lines)
