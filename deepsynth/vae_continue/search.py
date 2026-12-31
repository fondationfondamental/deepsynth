"""deepsynth/vae_continue/search.py

Phased hyperparameter search for TabVAE.

Each phase explores a subset of hyperparameters, building on the best
configuration found in the previous phase:

    Phase 1 – latent space dimension (z_dim) and KL target
    Phase 2 – β-controller parameters (beta_max, Kp, Ki)
    Phase 3 – batch size, number of epochs
    Phase 4 – network width (hidden_dim)

Results are cached in memory to avoid re-training identical configurations
across phases.

Output files:
    phased_search_results.csv   Per-config metrics across all phases.
    best_vae_config.json        Best config, used by the training step (train.py).

Module structure:
    1. SearchConfig dataclass        – all tunable hyperparameters in one place
    2. Data-loading helper           – load_dataset
    3. Evaluation helper             – evaluate_model
    4. Training helper               – train_and_eval
    5. Aggregation helper            – _aggregate_metrics
    6. Caching / phase runner        – get_config_key, run_phase
    7. search_continuous_vae()       – phase orchestration (the step, cfg and experiment); can run alone
"""

import json
import os
import random
import tempfile
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, random_split

from deepsynth.vae_continue.model import TabularDataset, train_vae, vae_loss
from deepsynth.utils.vae_runs import recorded_beta

from deepsynth.evaluation.fidelity import marginal_fidelity, mixed_association_matrix
from deepsynth.evaluation.tails import tail_mass_error
from deepsynth.utils.search_grid import SEARCH_KEYS
from deepsynth.config import Config, as_dict
from deepsynth.experiment import Experiment, run_from_command_line

GRID_KEYS = SEARCH_KEYS["continuous"]


# ---------------------------------------------------------------------------
# 1. Hyperparameter configuration dataclass
# ---------------------------------------------------------------------------


@dataclass
class SearchConfig:
    """All tunable hyperparameters for one TabVAE training run.

    Grouped logically to match the four search phases:
        Phase 1 : z_dim, target_kld
        Phase 2 : beta_max, Kp, Ki  (β PI-controller)
        Phase 3 : batch_size, epochs
        Phase 4 : hidden_dim
    """

    # Searched settings: no defaults, every value comes from the run config
    # (vae.<kind>_search / vae.<kind>_fallback)
    z_dim: int
    target_kld: float
    beta_max: float
    Kp: float
    Ki: float
    corr_ssim_weight: float  # structural (correlation-matrix SSIM) loss weight
    batch_size: int
    epochs: int
    hidden_dim: int


# ---------------------------------------------------------------------------
# 2. Data-loading helper
# ---------------------------------------------------------------------------


def load_dataset(csv_path):
    """Load the preprocessed dataset for hyperparameter search.

    Args:
        csv_path (str): Path to the preprocessed CSV.

    Returns:
        tuple:
            X_num (np.ndarray)            : Numeric array (N, n_num).
            X_cat (np.ndarray)            : Always empty array (N, 0).
            X_ord (np.ndarray)            : Always empty array (N, 0).
            cat_cardinalities (list[int]) : Always [].
            ord_cardinalities (list[int]) : Always [].
    """
    raw = pd.read_csv(
        csv_path, header=None, sep=",", low_memory=False, encoding="utf-8-sig"
    )

    column_names = raw.iloc[0].astype(str).str.strip()
    metadata = raw.iloc[1].astype(str).str.strip()
    metadata.index = column_names

    df = raw.iloc[2:].copy()
    df.columns = column_names

    cont_cols = metadata[metadata == "continue"].index.tolist()

    # Convert to numeric
    for col in cont_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float32)

    N = len(df)
    X_num = (
        df[cont_cols].to_numpy(dtype=np.float32)
        if cont_cols
        else np.empty((N, 0), dtype=np.float32)
    )

    X_cat = np.empty((N, 0), dtype=np.int64)
    X_ord = np.empty((N, 0), dtype=np.int64)

    return X_num, X_cat, X_ord, [], []


# ---------------------------------------------------------------------------
# 3. Evaluation helper
# ---------------------------------------------------------------------------


def draw_mixture_values(
    gmm_pi_logits: torch.Tensor,
    gmm_mus: torch.Tensor,
    gmm_log_sigmas: torch.Tensor,
    generator: torch.Generator,
) -> torch.Tensor:
    """Draw one value per patient and variable from the decoder's Gaussian mixture.

    Same rule as the final decoding (deepsynth/vae_continue/decode.py): a component k is drawn from
    softmax(pi), then a value from N(mu_k, sigma_k), with sigma clamped to [1e-4, 1e4]. The draws use
    the given generator only, so the global random state is left untouched.

    Args:
        gmm_pi_logits (torch.Tensor): Mixture logits, shape (N, n_num, K).
        gmm_mus (torch.Tensor): Component means, shape (N, n_num, K).
        gmm_log_sigmas (torch.Tensor): Component log standard deviations, shape (N, n_num, K).
        generator (torch.Generator): Seeded generator on the tensors' device.

    Returns:
        torch.Tensor: The drawn values, shape (N, n_num).

    Raises:
        ValueError: If the three tensors do not have the same 3-D shape.
    """
    if gmm_mus.dim() != 3 or gmm_pi_logits.shape != gmm_mus.shape or gmm_log_sigmas.shape != gmm_mus.shape:
        raise ValueError("gmm_pi_logits, gmm_mus and gmm_log_sigmas must share one (N, n_num, K) shape, got "
                         f"{tuple(gmm_pi_logits.shape)}, {tuple(gmm_mus.shape)}, {tuple(gmm_log_sigmas.shape)}")
    n_rows, n_num, n_components = gmm_mus.shape
    if n_rows * n_num == 0:
        return gmm_mus.new_empty((n_rows, n_num))
    pi = torch.softmax(gmm_pi_logits, dim=-1)
    component = torch.multinomial(pi.reshape(-1, n_components), num_samples=1,
                                  generator=generator).view(n_rows, n_num, 1)
    mu_k = gmm_mus.gather(-1, component).squeeze(-1)
    sigma_k = torch.exp(gmm_log_sigmas).clamp(1e-4, 1e4).gather(-1, component).squeeze(-1)
    noise = torch.randn(mu_k.shape, generator=generator, device=mu_k.device, dtype=mu_k.dtype)
    return mu_k + sigma_k * noise


def _decoder_tail_error(real_df: pd.DataFrame, synth_df: pd.DataFrame, levels: list[float]) -> float:
    """The tail mass error of the decoded validation values, over the columns with an observed value.

    Args:
        real_df (pd.DataFrame): Real validation values (NaN = missing).
        synth_df (pd.DataFrame): Decoded values, the same columns and missing cells.
        levels (list[float]): Tail levels (vae.continuous_score.tail_levels).

    Returns:
        float: The error (deepsynth/evaluation/tails.py, tail_mass_error).

    Raises:
        ValueError: If no tail ratio is defined (no column with enough distinct real values).
    """
    observed = [c for c in real_df.columns if real_df[c].notna().any() and synth_df[c].notna().any()]
    error = tail_mass_error(real_df[observed], synth_df[observed], levels) if observed else None
    if error is None:
        raise ValueError("vae.continuous_score.tail_weight > 0 needs a tail mass error, but no tail ratio is "
                         "defined on the validation patients (no continuous column with distinct observed values)")
    return error


def evaluate_model(
    model,
    X_num,
    X_cat,
    X_ord,
    cat_cardinalities,
    ord_cardinalities,
    batch_size,
    target_kld,
    device,
    training,
    score,
    draw_seed,
):
    """Evaluate a trained TabVAE and return a composite quality score.

    A 20 % validation split is created from the full dataset.  The function
    computes several latent-space diagnostics in addition to the ELBO:

      - latent_var    : Mean per-dimension variance of μ.
      - latent_indep  : 1 - mean |Spearman| between latent dimensions.
      - dead_dims     : Number of dimensions whose per-dim KL < score["dead_dim_threshold"].

    The decoded values compared with the real ones (w1_distance, frobenius_norm_normalized and the
    tail mass error) are the mixture mean (score["decoded_values"] = "mean") or one draw from the
    mixture, as the final decoding does ("draw", see draw_mixture_values).

    Composite score (lower is better), with the weights of the run config (vae.continuous_score):
        score = marginal_distance_weight x w1_distance
              + association_weight x frobenius_norm_normalized
              + val_loss_weight x val_loss
              + kld_gap_weight x |KLD - target| / target
              + dead_dims_weight x dead_ratio
              + latent_variance_weight x (1 - normalised_latent_var)
              + latent_independence_weight x (1 - latent_indep)
              + tail_weight x tail_mass_error   (only when tail_weight > 0)

    Args:
        model (nn.Module)              : Trained TabVAE.
        X_num (np.ndarray | None)      : Numeric data (N, n_num).
        X_cat (np.ndarray)             : Categorical data (N, n_cat).
        X_ord (np.ndarray)             : Ordinal data (N, n_ord).
        cat_cardinalities (list[int])  : Classes per categorical column.
        ord_cardinalities (list[int])  : Levels per ordinal column.
        batch_size (int)               : Batch size for the validation loop.
        target_kld (float)             : Desired KL divergence (PI set-point).
        device (str)                   : Torch device string.
        training (dict)                : Fixed training settings (val_ratio, mask_weight, ...).
        score (dict)                   : Score settings (weights, dead_dim_threshold, elbo_beta,
                                         decoded_values, tail_weight, tail_levels).
        draw_seed (int)                : Seed of the mixture draws (used only when decoded_values = "draw").

    Returns:
        dict[str, float]: Keys: val_elbo, kld_mean, latent_var, latent_indep,
                          dead_dims, w1_distance, frobenius_norm_normalized, score,
                          and tail_mass_error when tail_weight > 0.

    Raises:
        ValueError: If tail_weight > 0 and no tail mass error is defined (see _decoder_tail_error).
    """
    # The draws have their own generator: with decoded_values = "mean" nothing below uses it
    draw_generator = None
    if score["decoded_values"] == "draw":
        draw_generator = torch.Generator(device=device).manual_seed(draw_seed)

    full_ds = TabularDataset(X_num, X_cat, X_ord)
    val_size = int(len(full_ds) * training["val_ratio"])
    train_size = len(full_ds) - val_size
    _, val_ds = random_split(full_ds, [train_size, val_size])
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model.eval()
    val_loss = 0.0
    val_samples = 0
    mu_vals = []
    logvar_vals = []
    kld_total = 0.0
    kld_batches = 0

    # Collect data for per-column marginal/structural fidelity (kept as 2D
    # arrays with the observation mask so column identity survives — unlike
    # boolean-masking x_num[observed_mask], which flattens all columns into
    # one 1-D array and mixes their scales together).
    real_num_vals = []
    synthetic_num_vals = []
    mask_num_vals = []

    with torch.no_grad():
        for x_num, x_cat, x_ord, mask_num, mask_cat, mask_ord in val_dl:
            x_num = x_num.to(device)
            mask_num = mask_num.to(device)
            bs = x_num.shape[0]

            (
                num_mu,
                gmm_pi_logits,
                gmm_mus,
                gmm_log_sigmas,
                cat_logits,
                ord_out,
                num_mask_logits,
                cat_mask_logits,
                ord_mask_logits,
                mu,
                logvar,
            ) = model(x_num, mask_num=mask_num)

            # Collect per-column values (real vs. decoded: GMM mean or one GMM draw) for
            # marginal/structural fidelity, keeping the mask alongside so
            # missing entries can be excluded per-column downstream.
            if X_num is not None and X_num.shape[1] > 0:
                decoded = num_mu
                if draw_generator is not None:
                    decoded = draw_mixture_values(gmm_pi_logits, gmm_mus, gmm_log_sigmas, draw_generator)
                real_num_vals.append(x_num.cpu().numpy())
                synthetic_num_vals.append(decoded.cpu().numpy())
                mask_num_vals.append(mask_num.cpu().numpy())

            # β=1 gives the standard ELBO for a fair cross-config comparison (no SSIM or quantile term); its
            # likelihood term averages the cells as the training does (vae.continuous_training.reconstruction_average)
            loss, _, _, _, _, _, _, _ = vae_loss(
                num_mu,
                gmm_pi_logits,
                gmm_mus,
                gmm_log_sigmas,
                cat_logits,
                ord_out,
                num_mask_logits,
                cat_mask_logits,
                ord_mask_logits,
                x_num,
                x_cat,
                x_ord,
                mask_num,
                mask_cat,
                mask_ord,
                mu,
                logvar,
                beta=score["elbo_beta"],
                mask_weight=training["mask_weight"],
                ssim_mask_threshold=training["ssim_mask_threshold"],
                ssim_alpha=training["ssim_alpha"],
                ssim_min_batch=training["ssim_min_batch"],
                mean_anchor_weight=training["mean_anchor_weight"],
                gumbel_tau=training["gumbel_tau"],
                reconstruction_average=training["reconstruction_average"],
            )
            val_loss += loss.item() * bs
            val_samples += bs
            mu_vals.append(mu.cpu().numpy())
            logvar_vals.append(logvar.cpu().numpy())
            kld_batch = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
            kld_total += kld_batch.item()
            kld_batches += 1

    val_loss /= val_samples
    kld_mean = kld_total / max(kld_batches, 1)

    # Per-column marginal (mean Wasserstein) and structural (Frobenius)
    # fidelity between real values and the decoded GMM mean, via the same
    # functions the pipeline is actually evaluated with.
    w1_distance = 0.0
    frobenius_normalized = 0.0
    tail_error = None
    if real_num_vals and synthetic_num_vals:
        all_real = np.concatenate(real_num_vals, axis=0)
        all_synth = np.concatenate(synthetic_num_vals, axis=0)
        all_mask = np.concatenate(mask_num_vals, axis=0).astype(bool)
        col_names = [f"num_{i}" for i in range(all_real.shape[1])]

        real_df = pd.DataFrame(all_real, columns=col_names).where(all_mask)
        synth_df = pd.DataFrame(all_synth, columns=col_names).where(all_mask)

        _, marginal_summary = marginal_fidelity(real_df, synth_df, col_names, [])
        w1_distance = float(marginal_summary["mean"].get("continuous", 0.0))

        real_assoc = mixed_association_matrix(real_df, col_names, [], [])
        synth_assoc = mixed_association_matrix(synth_df, col_names, [], [])
        diff = np.nan_to_num((real_assoc - synth_assoc).to_numpy(), nan=0.0)
        frobenius_normalized = float(np.linalg.norm(diff, ord="fro") / diff.size ** 0.5) if diff.size else 0.0

        if score["tail_weight"] > 0:
            tail_error = _decoder_tail_error(real_df, synth_df, list(score["tail_levels"]))

    if score["tail_weight"] > 0 and tail_error is None:
        raise ValueError("vae.continuous_score.tail_weight > 0 needs continuous columns to score the tails")

    # Latent-space diagnostics
    mu_np = np.concatenate(mu_vals, axis=0)
    logvar_np = np.concatenate(logvar_vals, axis=0)

    # Per-dimension KL; dimensions with KL < dead_dim_threshold are considered "dead"
    kl_per_dim = -0.5 * (1 + logvar_np - mu_np**2 - np.exp(logvar_np))
    kl_per_dim = kl_per_dim.mean(axis=0)
    dead_dims = int((kl_per_dim < score["dead_dim_threshold"]).sum())

    df_latent = pd.DataFrame(mu_np, columns=[f"z{i}" for i in range(mu_np.shape[1])])
    latent_var = df_latent.var(axis=0).mean()

    latent_corr = df_latent.corr(method="spearman")
    latent_indep = (
        1
        - np.abs(
            latent_corr.values[np.triu_indices_from(latent_corr.values, k=1)]
        ).mean()
    )

    # Composite score (lower is better)
    z_dim = max(mu_np.shape[1], 1)
    kld_gap = abs(kld_mean - target_kld) / max(target_kld, 1e-6)
    dead_ratio = dead_dims / z_dim
    latent_var_norm = latent_var / (latent_var + 1.0)
    latent_indep_norm = latent_indep

    # Composite score (lower is better). The weights come from the run config. In the original
    # setting the fidelity terms (w1_distance, frobenius_norm_normalized) dominate since they are
    # what the pipeline is actually evaluated on; the ELBO/latent-diagnostic terms have a reduced
    # weight as guardrails against collapsed/divergent runs.
    total = (
        score["marginal_distance_weight"] * w1_distance
        + score["association_weight"] * frobenius_normalized
        + score["val_loss_weight"] * val_loss
        + score["kld_gap_weight"] * kld_gap
        + score["dead_dims_weight"] * dead_ratio
        + score["latent_variance_weight"] * (1.0 - latent_var_norm)
        + score["latent_independence_weight"] * (1.0 - latent_indep_norm)
    )
    # Added only when on, so the score (and the saved metrics) stay exactly as before with tail_weight = 0
    if tail_error is not None:
        total = total + score["tail_weight"] * tail_error

    metrics = {
        "val_elbo": val_loss,
        "kld_mean": kld_mean,
        "latent_var": latent_var,
        "latent_indep": latent_indep,
        "dead_dims": dead_dims,
        "w1_distance": w1_distance,
        "frobenius_norm_normalized": frobenius_normalized,
        "score": total,
    }
    if tail_error is not None:
        metrics["tail_mass_error"] = tail_error
    return metrics


# ---------------------------------------------------------------------------
# 4. Training helper
# ---------------------------------------------------------------------------


def _set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_and_eval(
    cfg, X_num, X_cat, X_ord, cat_cardinalities, ord_cardinalities, device, training, score, seed=None
):
    """Train a TabVAE with the given config, then evaluate it.

    Args:
        cfg (SearchConfig)             : Hyperparameter configuration.
        X_num (np.ndarray | None)      : Numeric data (N, n_num).
        X_cat, X_ord                   : Ignored (kept for API compatibility).
        cat_cardinalities, ord_cardinalities: Ignored.
        device (str)                   : Torch device string.
        seed (int | None)

    Returns:
        dict[str, float]: All keys from evaluate_model(), plus:
            beta_final (float | None) : Last β value logged during training.
            beta_ok (bool)            : True if β converged within bounds
                                        (beta_valid_min, βmax).
    """
    if seed is not None:
        _set_seed(seed)

    # train_vae saves its best epoch through out_prefix (it returns the last epoch's model, which is the
    # one scored here): keep that file in a temporary folder so nothing is written into the repository
    tmp_dir = tempfile.TemporaryDirectory()
    model, _, _, beta, *_ = train_vae(
        X_num=X_num,
        out_prefix=os.path.join(tmp_dir.name, "vae"),
        batch_size=cfg.batch_size,
        epochs=cfg.epochs,
        z_dim=cfg.z_dim,
        val_ratio=training["val_ratio"],
        patience=training["patience"],
        beta_init=training["beta_init"],
        beta_min=training["beta_min"],
        beta_max=cfg.beta_max,
        target_kld=cfg.target_kld,
        Kp=cfg.Kp,
        Ki=cfg.Ki,
        hidden_dim=cfg.hidden_dim,
        device=device,
        corr_ssim_weight=cfg.corr_ssim_weight,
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

    tmp_dir.cleanup()

    metrics = evaluate_model(
        model,
        X_num,
        X_cat,
        X_ord,
        [],
        [],
        cfg.batch_size,
        cfg.target_kld,
        device,
        training,
        score,
        draw_seed=seed if seed is not None else training["first_seed"],
    )

    # β validity check: a well-converged run sits strictly between beta_valid_min and beta_max
    beta_ok = True
    if beta_final is not None:
        if beta_final <= training["beta_valid_min"] or beta_final >= cfg.beta_max:
            beta_ok = False

    metrics["beta_final"] = beta_final
    metrics["beta_ok"] = beta_ok

    return metrics


# ---------------------------------------------------------------------------
# 5. Aggregation helper
# ---------------------------------------------------------------------------


def _aggregate_metrics(metrics_list):
    """Compute mean and coefficient of variation for each metric across runs.

    Args:
        metrics_list (list[dict]): One metrics dict per run (from train_and_eval).

    Returns:
        dict[str, float]: For each key k: {k}_mean and {k}_cv (tail_mass_error only when every run has it).
    """
    keys = [
        "val_elbo", "kld_mean", "latent_var", "latent_indep", "dead_dims",
        "w1_distance", "frobenius_norm_normalized", "score",
    ]
    if all("tail_mass_error" in m for m in metrics_list):
        keys.append("tail_mass_error")
    aggregated = {}
    for key in keys:
        values = np.array([m[key] for m in metrics_list], dtype=np.float64)
        mean_val = float(values.mean())
        std_val = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        denom = abs(mean_val) if abs(mean_val) > 1e-12 else 1e-12
        aggregated[f"{key}_mean"] = mean_val
        aggregated[f"{key}_cv"] = 100.0 * std_val / denom
    return aggregated


# ---------------------------------------------------------------------------
# 6. Caching and phase runner
# ---------------------------------------------------------------------------
# Prevents re-training the same configuration when it appears in multiple phases.
config_cache = {}


def get_config_key(cfg):
    """Build a hashable cache key from all tunable hyperparameters.

    The key is a tuple of every field in SearchConfig so that two configs
    that differ on any parameter produce different keys.

    Args:
        cfg (SearchConfig): Configuration to hash.

    Returns:
        tuple: Hashable key unique to this hyperparameter combination.
    """
    key_parts = [
        cfg.z_dim,
        cfg.target_kld,
        cfg.beta_max,
        cfg.Kp,
        cfg.Ki,
        cfg.batch_size,
        cfg.epochs,
        cfg.hidden_dim,
        cfg.corr_ssim_weight,
    ]
    return tuple(key_parts)


def run_phase(
    label,
    configs,
    X_num,
    X_cat,
    X_ord,
    cat_cardinalities,
    ord_cardinalities,
    device,
    training,
    score,
):
    """Run one search phase: train + evaluate every config, aggregate runs.

    For each configuration:
      - If the config is already in config_cache, skip training and reuse
        the cached result.
      - Otherwise, train n_runs times with different seeds and aggregate.
      - Configurations where all runs have β out of bounds are skipped
        (they indicate a divergent or collapsed training run).
      - Only valid runs (beta_ok == True) are included in the aggregation.

    Args:
        label (str)                    : Phase identifier ("phase1", …).
        configs (list[SearchConfig])   : Configurations to evaluate.
        X_num (np.ndarray | None)      : Numeric data (N, n_num).
        X_cat (np.ndarray)             : Categorical data (N, n_cat).
        X_ord (np.ndarray)             : Ordinal data (N, n_ord).
        cat_cardinalities (list[int])  : Classes per categorical column.
        ord_cardinalities (list[int])  : Levels per ordinal column.
        device (str)                   : Torch device string.
        training (dict)                : Fixed training settings (search_runs = seeds per
                                         configuration, first_seed = first seed).
        score (dict)                   : Score settings (see evaluate_model).

    Returns:
        list[dict]: One result dict per accepted configuration, containing
            the config fields, aggregated metrics (_mean / _cv), valid_runs,
            total_runs, beta_success_rate, and the phase label.
    """
    global config_cache
    results = []
    n_runs = training["search_runs"]

    for cfg in configs:
        config_key = get_config_key(cfg)

        # skip re-training
        if config_key in config_cache:
            print(
                f"Configuration already tested, results recuperated from config.cache: {cfg.__dict__}"
            )
            cached_result = config_cache[config_key]
            results.append(cached_result)
            print(f"  Mean score (cache): {cached_result['score_mean']:.4f}")
            continue

        # Train n_runs times with different seeds
        metrics_runs = []
        beta_ok_runs = []
        print(f"Testing configuration: {cfg.__dict__}")

        for run_idx in range(n_runs):
            metrics = train_and_eval(
                cfg,
                X_num,
                X_cat,
                X_ord,
                cat_cardinalities,
                ord_cardinalities,
                device,
                training,
                score,
                seed=training["first_seed"] + run_idx,
            )
            metrics_runs.append(metrics)
            beta_ok_runs.append(metrics["beta_ok"])

            beta_status = "OK" if metrics["beta_ok"] else "OUTSIDE LIMITS"
            beta_str = (
                f"{metrics['beta_final']:.6f}"
                if metrics["beta_final"] is not None
                else "N/A"
            )
            print(f"  Run {run_idx + 1}: beta={beta_str} {beta_status}")

        valid_runs_count = sum(beta_ok_runs)

        if valid_runs_count == 0:
            print("Configuration rejected: all runs have a beta outside limits")
            continue
        elif valid_runs_count < n_runs:
            print(f"Configuration partial: {valid_runs_count}/{n_runs} runs valid")
        else:
            print("Configuration valid: all runs OK")

        # ── Aggregate metrics over valid runs only ────────────────────────
        valid_metrics = [m for m in metrics_runs if m["beta_ok"]]

        if valid_metrics:
            aggregated = _aggregate_metrics(valid_metrics)
            result = {
                "phase": label,
                "n_runs": n_runs,
                **cfg.__dict__,
                **aggregated,
                "valid_runs": len(valid_metrics),
                "total_runs": n_runs,
                "beta_success_rate": len(valid_metrics) / n_runs,
            }
            results.append(result)
            config_cache[config_key] = result
            print("  Results saved in cache")
        else:
            print("No valid run to aggregate")

    return results


# ---------------------------------------------------------------------------
# 7. Phase orchestration (the step) and its command line
# ---------------------------------------------------------------------------


def search_continuous_vae(cfg: Config, experiment: Experiment) -> None:
    """Search the settings of the continuous VAE, phase by phase, and save the best configuration.

    Each phase receives the best hyperparameters found in the previous one as fixed values,
    then searches only its own subset. A phase not in vae.search_phases uses the fallback values.

    Args:
        cfg (Config): The run config (vae.search_phases, vae.continuous_search / _fallback / _training / _score).
        experiment (Experiment): The experiment folder (reads the processed dataset, writes
            phased_search_results.csv and best_vae_config.json).
    """
    processed_csv = experiment.dataset_csv
    phases = list(cfg.vae.search_phases)
    results_csv = experiment.vae_cont_search_results
    best_config = experiment.vae_cont_best_config
    training = as_dict(cfg.vae.continuous_training)
    score = as_dict(cfg.vae.continuous_score)
    grid = as_dict(cfg.vae.continuous_search)
    fallback = as_dict(cfg.vae.continuous_fallback)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    X_num, X_cat, X_ord, cat_cardinalities, ord_cardinalities = load_dataset(
        processed_csv
    )

    # Base config provides the values of the settings not searched yet (the fallback values)
    base = SearchConfig(**{k: fallback[k] for k in GRID_KEYS})
    run_phases = {phase.strip() for phase in phases}

    # Accumulators for each phase's results (empty lists when phase is skipped)
    phase1_results = []
    phase2_results = []
    phase3_results = []
    phase4_results = []

    # ── Phase 1: latent dimension and KL target ───────────────────────────
    if "phase1" in run_phases:
        phase1_configs = [
            SearchConfig(**{**base.__dict__, "z_dim": z_dim, "target_kld": target_kld})
            for z_dim in grid["z_dim"]
            for target_kld in grid["target_kld"]
        ]
        phase1_results = run_phase(
            "phase1",
            phase1_configs,
            X_num,
            X_cat,
            X_ord,
            cat_cardinalities,
            ord_cardinalities,
            device,
            training,
            score,
        )
        best_phase1 = min(phase1_results, key=lambda r: r["score_mean"])
    else:
        # Fallback values so Phase 2 can still run (the fallback values)
        best_phase1 = {k: fallback[k] for k in ("z_dim", "target_kld")}

    # ── Phase 2: β PI-controller parameters ──────────────────────────────
    if "phase2" in run_phases:
        if best_phase1 is None:
            raise ValueError("Phase 2 requires phase 1 results.")
        phase2_configs = [
            SearchConfig(
                **{
                    **base.__dict__,
                    "z_dim": best_phase1["z_dim"],
                    "target_kld": best_phase1["target_kld"],
                    "beta_max": beta_max,
                    "Kp": Kp,
                    "Ki": Ki,
                    "corr_ssim_weight": corr_ssim_weight,
                }
            )
            for beta_max in grid["beta_max"]
            for Kp in grid["Kp"]
            for Ki in grid["Ki"]
            for corr_ssim_weight in grid["corr_ssim_weight"]
        ]
        phase2_results = run_phase(
            "phase2",
            phase2_configs,
            X_num,
            X_cat,
            X_ord,
            cat_cardinalities,
            ord_cardinalities,
            device,
            training,
            score,
        )
        best_phase2 = min(phase2_results, key=lambda r: r["score_mean"])
    else:
        best_phase2 = {k: fallback[k] for k in (
            "z_dim", "target_kld", "beta_max", "Kp", "Ki", "corr_ssim_weight")}

    # ── Phase 3: batch size and epoch count ───────────────────
    if "phase3" in run_phases:
        if best_phase2 is None:
            raise ValueError("Phase 3 requires phase 2 results.")
        phase3_configs = [
            SearchConfig(
                **{
                    **base.__dict__,
                    "z_dim": best_phase2["z_dim"],
                    "target_kld": best_phase2["target_kld"],
                    "beta_max": best_phase2["beta_max"],
                    "Kp": best_phase2["Kp"],
                    "Ki": best_phase2["Ki"],
                    "corr_ssim_weight": best_phase2["corr_ssim_weight"],
                    "batch_size": batch_size,
                    "epochs": epochs,
                }
            )
            for batch_size in grid["batch_size"]
            for epochs in grid["epochs"]
        ]
        phase3_results = run_phase(
            "phase3",
            phase3_configs,
            X_num,
            X_cat,
            X_ord,
            cat_cardinalities,
            ord_cardinalities,
            device,
            training,
            score,
        )
        best_phase3 = min(phase3_results, key=lambda r: r["score_mean"])
    else:
        best_phase3 = {k: fallback[k] for k in (
            "z_dim", "target_kld", "beta_max", "Kp", "Ki", "corr_ssim_weight",
            "batch_size", "epochs")}

    # ── Phase 4: network width ──────────────────────────────────────────
    if "phase4" in run_phases:
        if best_phase3 is None:
            raise ValueError("Phase 4 requires phase 3 results.")
        phase4_configs = [
            SearchConfig(
                **{
                    **base.__dict__,
                    "z_dim": best_phase3["z_dim"],
                    "target_kld": best_phase3["target_kld"],
                    "beta_max": best_phase3.get("beta_max", base.beta_max),
                    "Kp": best_phase3.get("Kp", base.Kp),
                    "Ki": best_phase3.get("Ki", base.Ki),
                    "corr_ssim_weight": best_phase3.get("corr_ssim_weight", base.corr_ssim_weight),
                    "batch_size": best_phase3.get("batch_size", base.batch_size),
                    "epochs": best_phase3.get("epochs", base.epochs),
                    "hidden_dim": hidden_dim,
                }
            )
            for hidden_dim in grid["hidden_dim"]
        ]
        phase4_results = run_phase(
            "phase4",
            phase4_configs,
            X_num,
            X_cat,
            X_ord,
            cat_cardinalities,
            ord_cardinalities,
            device,
            training,
            score,
        )
        best_phase4 = min(phase4_results, key=lambda r: r["score_mean"])
    else:
        best_phase4 = dict(fallback)

    # ── Save all phase results to CSV ─────────────────────────────────────
    results = phase1_results + phase2_results + phase3_results + phase4_results
    results_df = pd.DataFrame(results)
    results_df.to_csv(results_csv, index=False)
    print(f"Results saved to {results_csv}")

    # ── Extract and save the globally best configuration ──────────────────
    if results:
        # Pick the config with the lowest mean composite score across all phases
        best_result = min(results, key=lambda r: r["score_mean"])
        best_params = {
            "z_dim": best_result["z_dim"],
            "batch_size": best_result["batch_size"],
            "epochs": best_result["epochs"],
            "hidden_dim": best_result["hidden_dim"],
            "target_kld": best_result["target_kld"],
            "beta_max": best_result["beta_max"],
            "Kp": best_result["Kp"],
            "Ki": best_result["Ki"],
            "corr_ssim_weight": best_result["corr_ssim_weight"],
        }
        with open(best_config, "w") as f:
            json.dump(best_params, f, indent=2)
        print(f"Best configuration saved to {best_config}")
        print(f"Best score: {best_result['score_mean']:.6f}")
        print(f"Best phase: {best_result['phase']}")
    else:
        # No valid configs found → write defaults so the training step can proceed
        print("No results found, using default configuration")
        default_params = {k: getattr(base, k) for k in base.__dict__}
        with open(best_config, "w") as f:
            json.dump(default_params, f, indent=2)
        print(f"Default configuration saved to {best_config}")


if __name__ == "__main__":
    run_from_command_line(search_continuous_vae)
