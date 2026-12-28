"""deepsynth/diffusion/search.py

Search for the best diffusion model hyperparameters using a two-phase grid
search over training steps, learning rate, number of diffusion timesteps,
and noise scheduler type.

Each candidate configuration is trained once and the result is cached in
memory so that configurations shared across phases are never retrained.
The best configuration (lowest score) from each phase is saved to a JSON
file and the overall best across all phases is written to best_phase.json.

Score (lower is better), on the candidate decoded like the final synthetic table:
    fidelity (mean JSD + mean Wasserstein + Frobenius)
    + diffusion.score_latent_weight x (latent mean and std error)
    + diffusion.score_tail_weight x tail mass error (deepsynth/evaluation/tails.py; 0 = today's score)
The tail mass error is computed and saved for every candidate, whatever its weight.

Phase 1: grid search over (steps, num_timesteps, hidden_layers: the widths of the denoiser).
Phase 3: grid search over (lr, scheduler) using the best Phase 1 config.

Where the candidate values come from
    They are given by the run config (diffusion.search; the starting values
    diffusion.fallback). Nothing is built in here.
    The values used in the original setting (30000 steps, 3000 timesteps, lr 5e-5 / 1e-4,
    schedulers linear / cosine) have no documented origin in this repository. For reference,
    the Optuna search space of TabDDPM's original tuning script (tune_ddpm.py, in the TabDDPM repository)
    is: steps {5000, 20000, 30000}, num_timesteps {100, 1000}, lr from 1e-5 to 3e-3 (log
    scale), batch size {256, 4096}. 30000 is the top of its steps range; 3000 timesteps is not
    in that space. An earlier version of this grid was larger (steps {10000, 30000},
    timesteps {1000, 3000}, lr also 2e-5) and was reduced in May 2026 without a recorded reason.

Module structure:
    1. DiffusionConfig       – dataclass holding one run's hyperparameters
    2. get_config_key()      – cache key for a DiffusionConfig
    3. _latent_stats()       – compute quality statistics on generated latents
    4. _score()              – aggregate quality statistics into a scalar score
    5. _run_config()         – train + sample one configuration (its denoiser: denoiser_params)
    6. _phase1_configs()     – generate Phase 1 candidate configurations
    7. _phase3_configs()     – generate Phase 3 candidate configurations
    8. _run_phase()          – run all configurations in one phase with caching
    9. search_diffusion()    – the step (cfg, experiment); can run alone
"""

import json
import os
from dataclasses import dataclass, asdict
from typing import Iterable, List

import numpy as np
import pandas as pd
import torch

from deepsynth.diffusion.sample import sample
from deepsynth.diffusion.train import train

from deepsynth.evaluation.fidelity import load_synthetic, load_typed_real, marginal_fidelity, structural_fidelity
from deepsynth.evaluation.tails import tail_mass_error
from deepsynth.fusion.decode import decode_joint_latents
from deepsynth.utils.search_grid import SEARCH_KEYS
from deepsynth.diffusion.tail_weighting import sampling_weights
from deepsynth.diffusion.utils import denoiser_params, latent_transform_config
from deepsynth.config import Config, as_dict
from deepsynth.experiment import Experiment, run_from_command_line

GRID_KEYS = SEARCH_KEYS["diffusion"]


@dataclass
class DiffusionConfig:
    name: str
    steps: int
    lr: float
    num_timesteps: int
    scheduler: str
    hidden_layers: list[int]
    sample_batch_size: int
    clip_low: float
    clip_high: float
    sample_cats: bool
    sample_ords: bool
    cat_temp: float
    ord_temp: float


@dataclass(frozen=True)
class SearchSettings:
    """The settings shared by every candidate: the same training and sampling recipe as the final run."""
    latent_npy: str
    parent_root: str
    cond_npy: str | None
    cond_cardinalities: list[int] | None
    batch_size: int
    weight_decay: float
    gaussian_loss_type: str
    gaussian_parametrization: str
    use_min_snr: bool
    snr_gamma: float
    correlation_weight: float
    cfg_scale: float
    p_uncond: float
    device: str
    seed: int
    val_fraction: float
    test_fraction: float
    num_samples: int | None
    processed_csv: str | None
    joint_config_path: str | None
    vae_cat_metrics: str | None
    vae_cont_metrics: str | None
    vae_cat_model_dir: str | None
    vae_cont_model_dir: str | None
    decode_seed: int
    cont_std_max: float | None          # decoding.cont_std_max (None = off)
    block_std_max_ratio: float | None   # decoding.block_std_max_ratio (None = off)
    score_latent_weight: float
    score_tail_weight: float            # diffusion.score_tail_weight (0 = today's score)
    score_tail_levels: list[float]      # diffusion.score_tail_levels
    dropout: float                      # diffusion.dropout (the denoiser's widths come from each candidate)
    sample_weights: np.ndarray | None   # diffusion.tail_weighting: one weight per latent row (None = uniform batches)


config_cache = {}


def get_config_key(cfg: DiffusionConfig) -> tuple:
    """Generate a hashable cache key from the training-relevant fields of a DiffusionConfig.

    Only fields that affect training are included (steps, lr, num_timesteps,
    scheduler, hidden_layers). Decoding fields (cat_temp, ord_temp, sample_*) are included
    because they affect the sampling output stored on disk.

    Args:
        cfg (DiffusionConfig): Configuration to hash.

    Returns:
        tuple: Hashable key suitable for use as a dict key.
    """
    key_parts = [
        cfg.steps,
        cfg.lr,
        cfg.num_timesteps,
        cfg.scheduler,
        tuple(cfg.hidden_layers),
        cfg.sample_batch_size,
        cfg.clip_low,
        cfg.clip_high,
        cfg.sample_cats,
        cfg.sample_ords,
        cfg.cat_temp,
        cfg.ord_temp,
    ]
    return tuple(key_parts)


def _latent_stats(path: str) -> dict:
    """Compute quality statistics on a generated latent array.

    Measures how close the generated latents are to a standard normal
    distribution (mean ≈ 0, std ≈ 1), which is the target distribution
    imposed by the VAE and used by the diffusion model.

    Args:
        path (str): Path to a .npy file of shape (N, d_latent).

    Returns:
        dict with keys:
            latent_mean_abs     (float): Mean absolute value of per-dim means.
            latent_std_abs_err  (float): Mean absolute deviation of per-dim stds from 1.
            latent_min          (float): Global minimum value.
            latent_max          (float): Global maximum value.
    """
    arr = np.load(path)
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    return {
        "latent_mean_abs": float(np.mean(np.abs(mean))),
        "latent_std_abs_err": float(np.mean(np.abs(std - 1.0))),
        "latent_min": float(arr.min()),
        "latent_max": float(arr.max()),
    }


def _fidelity_stats(decoded_csv: str, processed_csv: str, tail_levels: list[float]) -> dict:
    """Decoded-space fidelity of one candidate: mean categorical JSD, mean
    continuous Wasserstein, and the mixed-type Frobenius norm, computed with
    the same functions the pipeline is ultimately evaluated with
    (deepsynth/evaluation/fidelity.py) against the real processed dataset;
    and the tail mass error of the continuous columns (deepsynth/evaluation/tails.py).

    Both tables hold normal scores: a tail threshold is a quantile and the normal score keeps the order of the
    values, so the tail masses are those of the original units (with the preprocessing clip, if any).

    Args:
        decoded_csv (str): The decoded candidate.
        processed_csv (str): The real processed dataset.
        tail_levels (list[float]): diffusion.score_tail_levels.

    Returns:
        dict: mean_jsd, mean_wasserstein, frobenius_norm_normalized and tail_mass_error (None without a
            continuous column or a defined ratio).
    """
    real, continuous_cols, ordinal_cols, nominal_cols = load_typed_real(processed_csv)
    categorical_cols = ordinal_cols + nominal_cols
    synth = load_synthetic(decoded_csv, real.columns.tolist(), categorical_cols=categorical_cols)

    _, marginal_summary = marginal_fidelity(real, synth, continuous_cols, categorical_cols)
    _, _, structural_summary = structural_fidelity(real, synth, continuous_cols, ordinal_cols, nominal_cols)

    return {
        "mean_jsd": float(marginal_summary["mean"].get("categorical", 0.0)),
        "mean_wasserstein": float(marginal_summary["mean"].get("continuous", 0.0)),
        "frobenius_norm_normalized": structural_summary["frobenius_norm_normalized"],
        "tail_mass_error": (tail_mass_error(real[continuous_cols], synth[continuous_cols], tail_levels)
                            if continuous_cols else None),
    }


def _score(stats: dict, latent_weight: float, tail_weight: float) -> float:
    """
    Compute overall score for a diffusion configuration.

    Lower is better. Combines:
    - Statistical quality of generated latents (mean, std) — a cheap
      guardrail against a badly-calibrated latent space.
    - Decoded-space fidelity (mean JSD, mean Wasserstein, Frobenius norm)
      against real data, when available — this is the dominant term since
      it's what the pipeline is actually evaluated on.
    - With tail_weight > 0, the tail mass error of the decoded data (0 = the real tail masses).

    Args:
        stats (dict): The statistics of the candidate (_latent_stats, _fidelity_stats).
        latent_weight (float): diffusion.score_latent_weight.
        tail_weight (float): diffusion.score_tail_weight; 0 leaves the score exactly as before this setting.

    Returns:
        float: The score.

    Raises:
        ValueError: If tail_weight > 0 and the tail mass error is unavailable (no decoded data, no continuous
            column or no defined ratio): the score would silently ignore the tails.
    """
    stat_score = stats["latent_mean_abs"] + stats["latent_std_abs_err"]

    if "mean_jsd" in stats:
        fidelity_score = (
            stats["mean_jsd"] + stats["mean_wasserstein"] + stats["frobenius_norm_normalized"]
        )
        score = fidelity_score + latent_weight * stat_score
    else:
        score = stat_score

    if tail_weight > 0:     # added only when on, so that weight 0 gives the former score bit for bit
        if stats.get("tail_mass_error") is None:
            raise ValueError("diffusion.score_tail_weight > 0 needs the tail mass error of the decoded candidate "
                             "(decoded data with at least one continuous column with a defined tail)")
        score += tail_weight * stats["tail_mass_error"]
    return score


def _run_config(
    cfg: DiffusionConfig,
    settings: SearchSettings,
    T_dict: dict,
) -> dict:
    """Train and sample one diffusion configuration, then evaluate it.

    Skips training if model_ema.pt already exists in the run directory, and
    skips sampling if X_num_train.npy already exists. This makes the search
    resumable after interruption.

    Args:
        cfg (DiffusionConfig)       : Hyperparameters for this run.
        settings (SearchSettings)   : Settings shared by every candidate (device, seed, etc.).
        T_dict (dict)               : Tabular data processing parameters.

    Returns:
        dict: Merged result containing all DiffusionConfig fields, run_dir,
              latent statistics, and the scalar score.
    """
    run_dir = os.path.join(settings.parent_root, cfg.name)
    os.makedirs(run_dir, exist_ok=True)

    cond_cardinalities = settings.cond_cardinalities
    cond_npy = settings.cond_npy
    model_type = "mlp_multicond" if cond_cardinalities else "mlp"
    run_model_params = denoiser_params(cfg.hidden_layers, settings.dropout)
    if model_type == "mlp_multicond":
        run_model_params["p_uncond"] = settings.p_uncond

    # Check if model already exists (skip training if it does)
    model_path = os.path.join(run_dir, "model_ema.pt")
    if os.path.exists(model_path):
        print(f"  Model already exists at {model_path}, skipping training")
    else:
        train(
            parent_dir=run_dir,
            latent_npy=settings.latent_npy,
            continuous_npy=None,
            cond_npy=cond_npy,
            cond_cardinalities=cond_cardinalities,
            steps=cfg.steps,
            batch_size=settings.batch_size,
            lr=cfg.lr,
            weight_decay=settings.weight_decay,
            num_timesteps=cfg.num_timesteps,
            model_type=model_type,
            model_params=run_model_params,
            gaussian_loss_type=settings.gaussian_loss_type,
            scheduler=cfg.scheduler,
            use_min_snr=settings.use_min_snr,
            snr_gamma=settings.snr_gamma,
            T_dict=T_dict,
            device=torch.device(settings.device),
            seed=settings.seed,
            gaussian_parametrization=settings.gaussian_parametrization,
            correlation_weight=settings.correlation_weight,
            latent_val_frac=settings.val_fraction,
            latent_test_frac=settings.test_fraction,
            sample_weights=settings.sample_weights,
        )

    # Check if samples already exist (skip sampling if they do)
    latents_path = os.path.join(run_dir, "X_num_train.npy")
    if os.path.exists(latents_path):
        print(f"  Samples already exist at {latents_path}, skipping sampling")
    else:
        num_samples = settings.num_samples
        if num_samples is None:
            if settings.latent_npy and os.path.exists(settings.latent_npy):
                num_samples = int(np.load(settings.latent_npy, mmap_mode="r").shape[0])
            else:
                x_num_path = os.path.join(
                    run_dir, "vae_latents_dataset", "X_num_train.npy"
                )
                x_cat_path = os.path.join(
                    run_dir, "vae_latents_dataset", "X_cat_train.npy"
                )
                if os.path.exists(x_num_path):
                    num_samples = int(np.load(x_num_path, mmap_mode="r").shape[0])
                elif os.path.exists(x_cat_path):
                    num_samples = int(np.load(x_cat_path, mmap_mode="r").shape[0])
                else:
                    raise ValueError(
                        "num_samples is required when no dataset arrays are found."
                    )

        sample_model_params = dict(run_model_params)
        sample_T_dict = dict(T_dict)
        if model_type == "mlp_multicond":
            sample_model_params["cond_cardinalities"] = cond_cardinalities
            sample_T_dict["y_policy"] = None
            sample_model_params["p_uncond"] = 0.0

        sample(
            parent_dir=run_dir,
            real_data_path=os.path.join(run_dir, "vae_latents_dataset"),
            batch_size=cfg.sample_batch_size,
            num_samples=num_samples,
            model_type=model_type,
            model_params=sample_model_params,
            model_path=os.path.join(run_dir, "model_ema.pt"),
            num_timesteps=cfg.num_timesteps,
            gaussian_loss_type=settings.gaussian_loss_type,
            scheduler=cfg.scheduler,
            T_dict=sample_T_dict,
            clip_low=cfg.clip_low,
            clip_high=cfg.clip_high,
            device=torch.device(settings.device),
            seed=settings.seed,
            gaussian_parametrization=settings.gaussian_parametrization,
            cfg_scale=settings.cfg_scale if model_type == "mlp_multicond" else 1.0,
        )
    stats = _latent_stats(latents_path)

    # Decoded-space fidelity: decode exactly like the final synthetic table
    # (decode_joint_latents runs each VAE decoder in a fresh process, see deepsynth/fusion/decode.py).
    if settings.joint_config_path and settings.processed_csv and os.path.exists(settings.joint_config_path):
        if not (settings.vae_cat_metrics and settings.vae_cont_metrics and settings.vae_cat_model_dir and settings.vae_cont_model_dir):
            raise ValueError("joint_config_path needs vae_cat_metrics, vae_cont_metrics, "
                             "vae_cat_model_dir and vae_cont_model_dir")
        decoded_csv = os.path.join(run_dir, "synthetic_data_full.csv")
        if not os.path.exists(decoded_csv):
            decode_joint_latents(
                latents_joint_path=latents_path,
                joint_config_path=settings.joint_config_path,
                vae_cat_metrics=settings.vae_cat_metrics,
                vae_cont_metrics=settings.vae_cont_metrics,
                vae_cat_model_dir=settings.vae_cat_model_dir,
                vae_cont_model_dir=settings.vae_cont_model_dir,
                out_csv=decoded_csv,
                processed_csv=settings.processed_csv,
                seed=settings.decode_seed,
                cont_std_max=settings.cont_std_max,
                block_std_max_ratio=settings.block_std_max_ratio,
                sample_cats=cfg.sample_cats,
                sample_ords=cfg.sample_ords,
                cat_temp=cfg.cat_temp,
                ord_temp=cfg.ord_temp,
            )
        stats.update(_fidelity_stats(decoded_csv, settings.processed_csv, settings.score_tail_levels))

    return {
        **asdict(cfg),
        "run_dir": run_dir,
        **stats,
        "score": _score(stats, settings.score_latent_weight, settings.score_tail_weight),
    }


def _phase1_configs(grid: dict, fallback: dict, sampling: dict) -> List[DiffusionConfig]:
    """Generate Phase 1 candidate configurations.

    Performs a grid search over (steps, num_timesteps, hidden_layers) to find the best
    combination of training length, diffusion schedule granularity and denoiser width.
    The settings not searched yet (lr, scheduler) come from the fallback values.
    The width is in the candidate's name only when several widths are searched (one width: the names of the
    runs made before hidden_layers was searched).

    Args:
        grid (dict)     : Candidate values per setting (diffusion.search).
        fallback (dict) : One value per setting (diffusion.fallback).
        sampling (dict) : Sampling and decoding settings of the run config (same for every candidate).

    Returns:
        list[DiffusionConfig]: One config per (steps, num_timesteps, hidden_layers).
    """
    configs = []
    widths = grid["hidden_layers"]
    for steps in grid["steps"]:
        for num_timesteps in grid["num_timesteps"]:
            for hidden_layers in widths:
                name = f"p1_s{steps}_t{num_timesteps}"
                if len(widths) > 1:
                    name += "_h" + "x".join(str(w) for w in hidden_layers)
                configs.append(
                    DiffusionConfig(
                        name=name,
                        steps=steps,
                        lr=fallback["lr"],
                        num_timesteps=num_timesteps,
                        scheduler=fallback["scheduler"],
                        hidden_layers=list(hidden_layers),
                        **sampling,
                    )
                )
    return configs


def _phase3_configs(best: DiffusionConfig, grid: dict) -> List[DiffusionConfig]:
    """Generate Phase 3 candidate configurations.

    Performs a grid search over (lr, scheduler) while keeping the best
    (steps, num_timesteps, hidden_layers) found in Phase 1 fixed.

    Args:
        best (DiffusionConfig): Best configuration from Phase 1.
        grid (dict)           : Candidate values per setting (diffusion.search).

    Returns:
        list[DiffusionConfig]: One config per (lr, scheduler) pair.
    """
    configs = []
    for lr in grid["lr"]:
        for scheduler in grid["scheduler"]:
            name = f"p3_lr{lr}_{scheduler}"
            configs.append(
                DiffusionConfig(
                    name=name,
                    steps=best.steps,
                    lr=lr,
                    num_timesteps=best.num_timesteps,
                    scheduler=scheduler,
                    hidden_layers=list(best.hidden_layers),
                    sample_batch_size=best.sample_batch_size,
                    clip_low=best.clip_low,
                    clip_high=best.clip_high,
                    sample_cats=best.sample_cats,
                    sample_ords=best.sample_ords,
                    cat_temp=best.cat_temp,
                    ord_temp=best.ord_temp,
                )
            )
    return configs


def _run_phase(
    name: str, configs: Iterable[DiffusionConfig], settings: SearchSettings, T_dict
) -> List[dict]:
    """Run one search phase with caching support.

    For each configuration:
      - If the config is already in config_cache, skip training and reuse
        the cached result.
      - Otherwise, train and sample, then cache the result.

    Args:
        name: Phase identifier ("1", "2", "3").
        configs: Configurations to evaluate.
        settings: Settings shared by every candidate.
        T_dict: Tabular data processing parameters.

    Returns:
        list[dict]: One result dict per configuration.
    """
    global config_cache
    results = []

    for cfg in configs:
        config_key = get_config_key(cfg)

        # Check cache first
        if config_key in config_cache:
            print(
                f"[PHASE {name}] Configuration already tested, using cached result: {cfg.name}"
            )
            print(f"  Cache key: {config_key}")
            cached_result = config_cache[config_key]
            results.append(cached_result)
            print(f"  Score (cache): {cached_result['score']:.4f}")
            continue
        else:
            print(f"  Cache miss - key: {config_key}")
            print(f"  Current cache size: {len(config_cache)}")
            if config_cache:
                print(f"  Cached keys: {list(config_cache.keys())}")

        # Train and evaluate
        print(f"[PHASE {name}] Running {cfg.name}")
        result = _run_config(cfg, settings, T_dict)

        # Cache the result
        config_cache[config_key] = result
        results.append(result)
        print(f"  Score: {result['score']:.4f} (cached for future phases)")

    return results


def search_diffusion(cfg: Config, experiment: Experiment) -> None:
    """Search the diffusion training settings (phase 1: steps, num_timesteps, hidden_layers; phase 3: lr, scheduler).

    Every candidate is trained and sampled with the same recipe as the final run, then decoded like
    the final synthetic table and scored on the decoded data (lower is better).

    Args:
        cfg (Config): The run config (diffusion, decoding).
        experiment (Experiment): The experiment folder (reads the joint latents, the conditions and the
            trained VAEs; writes one folder per candidate, best_phase.json and the results in diffusion/search/).
    """
    diff, dec = cfg.diffusion, cfg.decoding
    latent_npy = experiment.joint_latents
    parent_root = experiment.diffusion_search_dir
    phases = list(diff.search_phases)
    grid = as_dict(diff.search)
    fallback = as_dict(diff.fallback)
    batch_size = diff.batch_size
    weight_decay = diff.weight_decay
    gaussian_loss_type = diff.gaussian_loss_type
    gaussian_parametrization = diff.gaussian_parametrization
    use_min_snr = diff.use_min_snr
    snr_gamma = diff.snr_gamma
    correlation_weight = diff.correlation_weight
    cfg_scale = diff.cfg_scale
    p_uncond = diff.p_uncond
    dropout = diff.dropout
    seed = diff.seed
    val_fraction = diff.val_fraction
    test_fraction = diff.test_fraction
    sample_batch_size = diff.sample_batch_size
    clip_low = diff.clip_low
    clip_high = diff.clip_high
    sample_cats = dec.sample_cats
    sample_ords = dec.sample_ords
    cat_temp = dec.cat_temp
    ord_temp = dec.ord_temp
    decode_seed = dec.seed
    score_latent_weight = diff.score_latent_weight
    score_tail_weight = diff.score_tail_weight
    score_tail_levels = list(diff.score_tail_levels)
    num_samples = None if diff.num_samples == "real" else diff.num_samples
    processed_csv = experiment.dataset_csv
    joint_config_path = experiment.joint_config
    vae_cat_metrics = experiment.vae_cat_metrics
    vae_cont_metrics = experiment.vae_cont_metrics
    vae_cat_model_dir = experiment.vae_cat_models
    vae_cont_model_dir = experiment.vae_cont_models
    cond_npy = experiment.cond_npy
    cond_cardinalities_json = experiment.cond_cardinalities

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if cond_cardinalities_json:
        with open(cond_cardinalities_json, "r") as f:
            cond_cfg = json.load(f)
        cond_cardinalities = cond_cfg["cardinalities"]
    else:
        cond_cardinalities = None

    settings = SearchSettings(
        latent_npy=latent_npy, parent_root=parent_root, cond_npy=cond_npy, cond_cardinalities=cond_cardinalities,
        batch_size=batch_size, weight_decay=weight_decay, gaussian_loss_type=gaussian_loss_type,
        gaussian_parametrization=gaussian_parametrization, use_min_snr=use_min_snr, snr_gamma=snr_gamma,
        correlation_weight=correlation_weight, cfg_scale=cfg_scale, p_uncond=p_uncond, device=device, seed=seed,
        val_fraction=val_fraction, test_fraction=test_fraction, num_samples=num_samples,
        processed_csv=processed_csv, joint_config_path=joint_config_path,
        vae_cat_metrics=vae_cat_metrics, vae_cont_metrics=vae_cont_metrics,
        vae_cat_model_dir=vae_cat_model_dir, vae_cont_model_dir=vae_cont_model_dir,
        decode_seed=decode_seed, cont_std_max=dec.cont_std_max, block_std_max_ratio=dec.block_std_max_ratio,
        score_latent_weight=score_latent_weight, score_tail_weight=score_tail_weight,
        score_tail_levels=score_tail_levels, dropout=dropout,
        sample_weights=sampling_weights(diff.tail_weighting, processed_csv, experiment.metadata_json),
    )

    T_dict = latent_transform_config(seed)

    # sampling and decoding settings: the same for every candidate
    sampling = {
        "sample_batch_size": sample_batch_size,
        "clip_low": clip_low,
        "clip_high": clip_high,
        "sample_cats": sample_cats,
        "sample_ords": sample_ords,
        "cat_temp": cat_temp,
        "ord_temp": ord_temp,
    }

    phases = {p.strip() for p in phases if p.strip()}
    os.makedirs(parent_root, exist_ok=True)

    results = []

    if "phase1" in phases:
        phase1_results = _run_phase("1", _phase1_configs(grid, fallback, sampling), settings, T_dict)
        results.extend(phase1_results)
        best_p1 = min(phase1_results, key=lambda r: r["score"])
        with open(
            os.path.join(parent_root, "best_phase1.json"), "w", encoding="utf-8"
        ) as f:
            json.dump(best_p1, f, indent=2)
    else:
        best_p1 = {
            "name": "p1_default",
            "steps": fallback["steps"],
            "lr": fallback["lr"],
            "num_timesteps": fallback["num_timesteps"],
            "scheduler": fallback["scheduler"],
            "hidden_layers": list(fallback["hidden_layers"]),
            **sampling,
        }

    if "phase2" in phases:
        print(
            "[INFO] phase2 is ignored as these parameters belong to decoding, not diffusion training. "
        )

    if "phase3" in phases:
        if best_p1 is not None:
            best_cfg = DiffusionConfig(
                name=best_p1["name"],
                steps=int(best_p1["steps"]),
                lr=float(best_p1["lr"]),
                num_timesteps=int(best_p1["num_timesteps"]),
                scheduler=best_p1["scheduler"],
                hidden_layers=[int(w) for w in best_p1["hidden_layers"]],
                sample_batch_size=int(best_p1["sample_batch_size"]),
                clip_low=float(best_p1["clip_low"]),
                clip_high=float(best_p1["clip_high"]),
                sample_cats=bool(best_p1["sample_cats"]),
                sample_ords=bool(best_p1["sample_ords"]),
                cat_temp=float(best_p1["cat_temp"]),
                ord_temp=float(best_p1["ord_temp"]),
            )
        else:
            raise ValueError("phase3 requires phase1 (best config).")

        phase3_results = _run_phase(
            "3", _phase3_configs(best_cfg, grid), settings, T_dict
        )
        results.extend(phase3_results)
        best_p3 = min(phase3_results, key=lambda r: r["score"])
        with open(
            os.path.join(parent_root, "best_phase3.json"), "w", encoding="utf-8"
        ) as f:
            json.dump(best_p3, f, indent=2)

    if results:
        pd.DataFrame(results).to_csv(
            os.path.join(parent_root, "diffusion_search_results.csv"), index=False
        )

        # Save overall best configuration across all phases
        best_overall = min(results, key=lambda r: r["score"])
        with open(
            os.path.join(parent_root, "best_phase.json"), "w", encoding="utf-8"
        ) as f:
            json.dump(best_overall, f, indent=2)
        print(f"\n[SUMMARY] Best overall configuration saved to best_phase.json")
        print(f"  Score: {best_overall['score']:.4f}")
        print(f"  Config: {best_overall['name']}")


if __name__ == "__main__":
    run_from_command_line(search_diffusion)
