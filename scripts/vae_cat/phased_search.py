"""scripts/vae_cat/phased_search.py

Phased hyperparameter search for TabVAE.

Each phase explores a subset of hyperparameters, building on the best
configuration found in the previous phase:

    Phase 1 – latent space dimension (z_dim) and KL target
    Phase 2 – β-controller parameters (beta_max, Kp, Ki)
    Phase 3 – embedding size, batch size, number of epochs
    Phase 4 – network width (hidden_dim)

Results are cached in memory to avoid re-training identical configurations
across phases.

Output files:
    phased_search_results.csv   Per-config metrics across all phases.
    best_vae_config.json        Best config to be used by run_training.py.

Module structure:
    1. SearchConfig dataclass        – all tunable hyperparameters in one place
    2. Data-loading helper           – load_dataset
    3. Evaluation helper             – evaluate_model
    4. Training helper               – train_and_eval
    5. Aggregation helper            – _aggregate_metrics
    6. Caching / phase runner        – get_config_key, run_phase
    7. main()                        – CLI entry point and phase orchestration
"""

import argparse
import json
import os
import random
import re
import sys
import tempfile
from dataclasses import dataclass
from io import StringIO

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, random_split

from vae_tabular import TabularDataset, train_vae, vae_loss

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "eval"))
from fidelity_eval import marginal_fidelity, mixed_association_matrix
from scripts.utils.score_config import parse_score
from scripts.utils.search_grid import SEARCH_KEYS, parse_search_fallback, parse_search_grid
from scripts.utils.training_config import parse_training

GRID_KEYS = SEARCH_KEYS["categorical"]


# ---------------------------------------------------------------------------
# 1. Hyperparameter configuration dataclass
# ---------------------------------------------------------------------------


@dataclass
class SearchConfig:
    """All tunable hyperparameters for one TabVAE training run.

    Grouped logically to match the four search phases:
        Phase 1 : z_dim, target_kld
        Phase 2 : beta_max, Kp, Ki  (β PI-controller)
        Phase 3 : emb_dim, batch_size, epochs
        Phase 4 : hidden_dim
    """

    # Searched settings: no defaults, every value comes from the run config
    # (--search_grid / --search_fallback)
    z_dim: int
    target_kld: float
    beta_max: float
    Kp: float
    Ki: float
    corr_ssim_weight: float  # structural (correlation-matrix SSIM) loss weight
    emb_dim: int
    batch_size: int
    epochs: int
    hidden_dim: int


# ---------------------------------------------------------------------------
# 2. Data-loading helper
# ---------------------------------------------------------------------------


def load_dataset(csv_path):
    """Load the preprocessed dataset for hyperparameter search.

    The CSV is expected to already contain integer-encoded categorical and
    ordinal variables (0, 1, 2, ...) with -1 for missing values.

    Args:
        csv_path (str): Path to the preprocessed CSV.

    Returns:
        tuple:
            X_num (None)                  : Reserved; always None for now.
            X_cat (np.ndarray)            : Categorical array (N, n_cat); -1 = missing.
            X_ord (np.ndarray)            : Ordinal array (N, n_ord); -1 = missing.
            cat_cardinalities (list[int]) : Classes per categorical column.
            ord_cardinalities (list[int]) : Levels per ordinal column.
    """
    raw = pd.read_csv(
        csv_path, header=None, sep=",", low_memory=False, encoding="utf-8-sig"
    )

    column_names = raw.iloc[0].astype(str).str.strip()
    metadata = raw.iloc[1].astype(str).str.strip()
    metadata.index = column_names

    df = raw.iloc[2:].copy()
    df.columns = column_names

    cat_cols = [c for c in metadata[metadata == "cat"].index if c != "usubjid"]
    ord_cols = [c for c in metadata[metadata == "ord"].index if c != "usubjid"]

    # Convert to numeric (already encoded integers in the CSV)
    for col in cat_cols + ord_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.int64)

    N = len(df)
    X_num = None  # continuous features excluded from training

    X_cat = (
        df[cat_cols].to_numpy(dtype=np.int64)
        if cat_cols
        else np.empty((N, 0), dtype=np.int64)
    )
    X_ord = (
        df[ord_cols].to_numpy(dtype=np.int64)
        if ord_cols
        else np.empty((N, 0), dtype=np.int64)
    )

    # Cardinality = max observed value + 1 (ignoring -1 for missing)
    def get_cardinalities(X):
        if X.shape[1] == 0:
            return []
        return [
            int(np.max(X[:, j][X[:, j] != -1]) + 1) if np.any(X[:, j] != -1) else 0
            for j in range(X.shape[1])
        ]

    cat_cardinalities = get_cardinalities(X_cat)
    ord_cardinalities = get_cardinalities(X_ord)

    return X_cat, X_ord, cat_cardinalities, ord_cardinalities


# ---------------------------------------------------------------------------
# 3. Evaluation helper
# ---------------------------------------------------------------------------


def _decode_cat_ord(cat_logits, ord_logits, cat_cardinalities, ord_cardinalities):
    """Deterministic decode of cat/ord logits into integer codes, matching
    the default (non-sampling) branch of decode_latents_diffusion_cat.py's
    decode_latents(): argmax for categoricals (missing-token logit zeroed
    out first) and rounded expected-value for ordinals."""
    cat_codes = []
    for i, logits in enumerate(cat_logits):
        logits_valid = logits.clone()
        logits_valid[:, cat_cardinalities[i]] = -1e9
        cat_codes.append(torch.argmax(logits_valid, dim=1))

    ord_codes = []
    for i, logits in enumerate(ord_logits):
        missing_token = ord_cardinalities[i]
        logits_valid = logits[:, :missing_token]
        probs = torch.softmax(logits_valid, dim=1)
        class_ids = torch.arange(logits_valid.size(1), device=logits.device).float()
        preds = torch.round((probs * class_ids).sum(dim=1)).long()
        ord_codes.append(preds.clamp(0, missing_token - 1))

    cat_arr = torch.stack(cat_codes, dim=1).cpu().numpy() if cat_codes else np.empty((logits.shape[0], 0))
    ord_arr = torch.stack(ord_codes, dim=1).cpu().numpy() if ord_codes else np.empty((logits.shape[0], 0))
    return cat_arr, ord_arr


def _decoded_fidelity(real_cat, real_ord, synth_cat, synth_ord, mask_cat, mask_ord):
    """Marginal JSD + structural Frobenius between real and decoded-synthetic
    cat/ord codes (masked-out / missing entries excluded via NaN)."""
    n_cat, n_ord = real_cat.shape[1], real_ord.shape[1]
    cat_names = [f"cat_{i}" for i in range(n_cat)]
    ord_names = [f"ord_{i}" for i in range(n_ord)]

    def _to_df(cat, ordv, mcat, mord):
        df = pd.DataFrame(
            np.concatenate([cat.astype(float), ordv.astype(float)], axis=1),
            columns=cat_names + ord_names,
        )
        mask = np.concatenate([mcat, mord], axis=1).astype(bool)
        df = df.where(mask)
        return df

    real_df = _to_df(real_cat, real_ord, mask_cat, mask_ord)
    synth_df = _to_df(synth_cat, synth_ord, mask_cat, mask_ord)

    cat_ord_names = cat_names + ord_names
    if not cat_ord_names:
        return {"mean_jsd": 0.0, "frobenius_norm_normalized": 0.0}

    _, marginal_summary = marginal_fidelity(real_df, synth_df, [], cat_ord_names)
    mean_jsd = float(marginal_summary["mean"].get("categorical", 0.0))

    real_assoc = mixed_association_matrix(real_df, [], ord_names, cat_names)
    synth_assoc = mixed_association_matrix(synth_df, [], ord_names, cat_names)
    diff = np.nan_to_num((real_assoc - synth_assoc).to_numpy(), nan=0.0)
    frobenius_normalized = float(np.linalg.norm(diff, ord="fro") / diff.size ** 0.5) if diff.size else 0.0

    return {"mean_jsd": mean_jsd, "frobenius_norm_normalized": frobenius_normalized}


def evaluate_model(
    model,
    X_cat,
    X_ord,
    cat_cardinalities,
    ord_cardinalities,
    batch_size,
    target_kld,
    device,
    training,
    score,
    # X_num kept for backward-compat call sites; always ignored
    X_num=None,
):
    """Evaluate a trained TabVAE and return a composite quality score.

    A validation split (share training["val_ratio"]) is drawn from the full dataset.
    The function computes several latent-space diagnostics in addition to the ELBO:

      - latent_var    : Mean per-dimension variance of μ.
      - latent_indep  : 1 - mean |Spearman| between latent dimensions.
      - dead_dims     : Number of dimensions whose per-dim KL < score["dead_dim_threshold"].

    Composite score (lower is better), with the weights of the run config (vae.categorical_score):
        score = marginal_distance_weight x mean_jsd
              + association_weight x frobenius_norm_normalized
              + val_loss_weight x val_loss
              + kld_gap_weight x |KLD - target| / target
              + dead_dims_weight x dead_ratio
              + latent_variance_weight x (1 - normalised_latent_var)
              + latent_independence_weight x (1 - latent_indep)

    Args:
        model (nn.Module)              : Trained TabVAE.
        X_cat (np.ndarray)             : Categorical data (N, n_cat).
        X_ord (np.ndarray)             : Ordinal data (N, n_ord).
        cat_cardinalities (list[int])  : Classes per categorical column.
        ord_cardinalities (list[int])  : Levels per ordinal column.
        batch_size (int)               : Batch size for the validation loop.
        target_kld (float)             : Desired KL divergence (PI set-point).
        device (str)                   : Torch device string.
        training (dict)                : Fixed training settings (val_ratio, mask_weight, ...).
        score (dict)                   : Score settings (weights, dead_dim_threshold, elbo_beta).

    Returns:
        dict[str, float]: Keys: val_elbo, kld_mean, latent_var, latent_indep,
                          dead_dims, score.
    """
    full_ds = TabularDataset(None, X_cat, X_ord)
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

    real_cat_vals, real_ord_vals = [], []
    synth_cat_vals, synth_ord_vals = [], []
    mask_cat_vals, mask_ord_vals = [], []

    with torch.no_grad():
        for x_num, x_cat, x_ord, mask_num, mask_cat, mask_ord in val_dl:
            x_cat = x_cat.to(device)
            x_ord = x_ord.to(device)
            mask_cat = mask_cat.to(device)
            mask_ord = mask_ord.to(device)
            bs = x_cat.shape[0]

            (
                num_out,
                cat_logits,
                ord_logits,
                num_mask_logits,
                cat_mask_logits,
                ord_mask_logits,
                mu,
                logvar,
            ) = model(x_num, x_cat, x_ord, mask_num, mask_cat, mask_ord)

            # β=1 gives the standard ELBO for a fair cross-config comparison
            loss, _, _, _, _, _, _ = vae_loss(
                num_out,
                cat_logits,
                ord_logits,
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
                cat_cardinalities,
                ord_cardinalities,
                beta=score["elbo_beta"],
                mask_weight=training["mask_weight"],
                ssim_mask_threshold=training["ssim_mask_threshold"],
                ssim_alpha=training["ssim_alpha"],
                ssim_min_batch=training["ssim_min_batch"],
            )
            val_loss += loss.item() * bs
            val_samples += bs
            mu_vals.append(mu.cpu().numpy())
            logvar_vals.append(logvar.cpu().numpy())
            kld_batch = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
            kld_total += kld_batch.item()
            kld_batches += 1

            if cat_logits or ord_logits:
                synth_cat, synth_ord = _decode_cat_ord(
                    cat_logits, ord_logits, cat_cardinalities, ord_cardinalities
                )
                real_cat_vals.append(x_cat.cpu().numpy())
                real_ord_vals.append(x_ord.cpu().numpy())
                synth_cat_vals.append(synth_cat)
                synth_ord_vals.append(synth_ord)
                mask_cat_vals.append(mask_cat.cpu().numpy())
                mask_ord_vals.append(mask_ord.cpu().numpy())

    val_loss /= val_samples
    kld_mean = kld_total / max(kld_batches, 1)

    fidelity = _decoded_fidelity(
        np.concatenate(real_cat_vals, axis=0) if real_cat_vals else np.empty((0, 0)),
        np.concatenate(real_ord_vals, axis=0) if real_ord_vals else np.empty((0, 0)),
        np.concatenate(synth_cat_vals, axis=0) if synth_cat_vals else np.empty((0, 0)),
        np.concatenate(synth_ord_vals, axis=0) if synth_ord_vals else np.empty((0, 0)),
        np.concatenate(mask_cat_vals, axis=0) if mask_cat_vals else np.empty((0, 0)),
        np.concatenate(mask_ord_vals, axis=0) if mask_ord_vals else np.empty((0, 0)),
    )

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

    # Composite score (lower is better). The weights come from the run config. In the
    # original setting the fidelity terms (mean_jsd, frobenius_norm_normalized) dominate since
    # they are what the pipeline is actually evaluated on; the ELBO/latent-diagnostic terms have
    # a reduced weight as guardrails against collapsed/divergent runs.
    z_dim = max(mu_np.shape[1], 1)
    kld_gap = abs(kld_mean - target_kld) / max(target_kld, 1e-6)
    dead_ratio = dead_dims / z_dim
    latent_var_norm = latent_var / (latent_var + 1.0)
    latent_indep_norm = latent_indep

    total = (
        score["marginal_distance_weight"] * fidelity["mean_jsd"]
        + score["association_weight"] * fidelity["frobenius_norm_normalized"]
        + score["val_loss_weight"] * val_loss
        + score["kld_gap_weight"] * kld_gap
        + score["dead_dims_weight"] * dead_ratio
        + score["latent_variance_weight"] * (1.0 - latent_var_norm)
        + score["latent_independence_weight"] * (1.0 - latent_indep_norm)
    )

    return {
        "val_elbo": val_loss,
        "kld_mean": kld_mean,
        "latent_var": latent_var,
        "latent_indep": latent_indep,
        "dead_dims": dead_dims,
        "mean_jsd": fidelity["mean_jsd"],
        "frobenius_norm_normalized": fidelity["frobenius_norm_normalized"],
        "score": total,
    }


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
    cfg, X_cat, X_ord, cat_cardinalities, ord_cardinalities, device, training, score, seed=None,
    # X_num kept for backward-compat call sites; always ignored
    X_num=None,
):
    """Train a TabVAE with the given config, then evaluate it.

    Args:
        cfg (SearchConfig)             : Hyperparameter configuration.
        X_cat (np.ndarray)             : Categorical data (N, n_cat).
        X_ord (np.ndarray)             : Ordinal data (N, n_ord).
        cat_cardinalities (list[int])  : Classes per categorical column.
        ord_cardinalities (list[int])  : Levels per ordinal column.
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

    class OutputCapture:
        """Tee stdout to both the terminal and an in-memory buffer."""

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

    # train_vae saves and reloads its best epoch through out_prefix: keep that file in a
    # temporary folder so nothing is written into the repository
    tmp_dir = tempfile.TemporaryDirectory()
    output_capture = OutputCapture()
    sys.stdout = output_capture

    try:
        model = train_vae(
            X_cat=X_cat,
            X_ord=X_ord,
            cat_cardinalities=cat_cardinalities,
            ord_cardinalities=ord_cardinalities,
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
            emb_dim=cfg.emb_dim,
            device=device,
            corr_ssim_weight=cfg.corr_ssim_weight,
            learning_rate=training["learning_rate"],
            weight_decay=training["weight_decay"],
            grad_clip=training["grad_clip"],
            mask_weight=training["mask_weight"],
            ssim_mask_threshold=training["ssim_mask_threshold"],
            ssim_alpha=training["ssim_alpha"],
            ssim_min_batch=training["ssim_min_batch"],
        )
    finally:
        sys.stdout = output_capture.original_stdout

    # Parse the final β from the training log
    beta_final = None
    output_lines = output_capture.captured_output.getvalue().split("\n")
    for line in reversed(output_lines):
        if "beta=" in line and "Epoch" in line:
            match = re.search(r"beta=(\d+\.\d+)", line)
            if match:
                beta_final = float(match.group(1))
                break

    tmp_dir.cleanup()

    metrics = evaluate_model(
        model,
        X_cat,
        X_ord,
        cat_cardinalities,
        ord_cardinalities,
        cfg.batch_size,
        cfg.target_kld,
        device,
        training,
        score,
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
        dict[str, float]: For each key k: {k}_mean and {k}_cv.
    """
    keys = [
        "val_elbo", "kld_mean", "latent_var", "latent_indep", "dead_dims",
        "mean_jsd", "frobenius_norm_normalized", "score",
    ]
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
        cfg.emb_dim,
        cfg.batch_size,
        cfg.epochs,
        cfg.hidden_dim,
        cfg.corr_ssim_weight,
    ]
    return tuple(key_parts)


def run_phase(
    label,
    configs,
    X_cat,
    X_ord,
    cat_cardinalities,
    ord_cardinalities,
    device,
    training,
    score,
    # X_num kept for backward-compat call sites; always ignored
    X_num=None,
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
            print(
                f"  Run {run_idx + 1}: beta={metrics['beta_final']:.6f} {beta_status}"
            )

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
# 7. CLI entry point and phase orchestration
# ---------------------------------------------------------------------------


def main():
    """Parse CLI arguments, orchestrate the four search phases, and save outputs.

    Each phase receives the best hyperparameters found in the previous one as
    fixed values, then searches only its own subset.  When a phase is skipped
    (via --phases), the --search_fallback values are used so later phases can still run.
    """
    parser = argparse.ArgumentParser(description="Phased VAE hyperparameter search")
    parser.add_argument(
        "--processed_csv",
        type=str,
        required=True,
        help="Path to processed CSV file",
    )
    parser.add_argument(
        "--phases",
        type=str,
        default="phase1,phase2,phase3,phase4",
        help="Comma-separated list of phases to run",
    )
    parser.add_argument(
        "--results_csv",
        type=str,
        required=True,
        help="Output CSV file for results",
    )
    parser.add_argument(
        "--best_config",
        type=str,
        required=True,
        help="Output JSON file for best configuration",
    )
    parser.add_argument(
        "--search_grid",
        type=str,
        required=True,
        help="JSON object: the candidate values searched for each setting, e.g. "
        '{"z_dim": [64, 128], "target_kld": [1.5], ...}. '
        "One value fixes the setting. Keys: " + ", ".join(GRID_KEYS),
    )
    parser.add_argument(
        "--search_fallback",
        type=str,
        required=True,
        help="JSON object: one value per setting (same keys as --search_grid), used for the "
        "phases skipped with --phases and, in phase 1, for the settings not searched yet.",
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
    training = parse_training(args.training, parser, "categorical")
    score = parse_score(args.score, parser)
    grid = parse_search_grid(args.search_grid, parser, GRID_KEYS)
    fallback = parse_search_fallback(args.search_fallback, parser, GRID_KEYS)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    X_cat, X_ord, cat_cardinalities, ord_cardinalities = load_dataset(
        args.processed_csv
    )

    # Base config provides the values of the settings not searched yet (--search_fallback)
    base = SearchConfig(**{k: fallback[k] for k in GRID_KEYS})
    run_phases = {phase.strip() for phase in args.phases.split(",")}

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
        # Fallback values so Phase 2 can still run (--search_fallback)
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

    # ── Phase 3: embeddings, batch size and epoch count ───────────────────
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
                    "emb_dim": emb_dim,
                    "batch_size": batch_size,
                    "epochs": epochs,
                }
            )
            for emb_dim in grid["emb_dim"]
            for batch_size in grid["batch_size"]
            for epochs in grid["epochs"]
        ]
        phase3_results = run_phase(
            "phase3",
            phase3_configs,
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
            "emb_dim", "batch_size", "epochs")}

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
                    "emb_dim": best_phase3.get("emb_dim", base.emb_dim),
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
    results_df.to_csv(args.results_csv, index=False)
    print(f"Results saved to {args.results_csv}")

    # ── Extract and save the globally best configuration ──────────────────
    if results:
        # Pick the config with the lowest mean composite score across all phases
        best_config = min(results, key=lambda r: r["score_mean"])
        best_params = {
            "emb_dim": best_config["emb_dim"],
            "z_dim": best_config["z_dim"],
            "batch_size": best_config["batch_size"],
            "epochs": best_config["epochs"],
            "hidden_dim": best_config["hidden_dim"],
            "target_kld": best_config["target_kld"],
            "beta_max": best_config["beta_max"],
            "Kp": best_config["Kp"],
            "Ki": best_config["Ki"],
            "corr_ssim_weight": best_config["corr_ssim_weight"],
        }
        with open(args.best_config, "w") as f:
            json.dump(best_params, f, indent=2)
        print(f"Best configuration saved to {args.best_config}")
        print(f"Best score: {best_config['score_mean']:.6f}")
        print(f"Best phase: {best_config['phase']}")
    else:
        # No valid configs found → write defaults so run_training.py can proceed
        print("No results found, using default configuration")
        default_params = {k: getattr(base, k) for k in base.__dict__}
        with open(args.best_config, "w") as f:
            json.dump(default_params, f, indent=2)
        print(f"Default configuration saved to {args.best_config}")


if __name__ == "__main__":
    main()
