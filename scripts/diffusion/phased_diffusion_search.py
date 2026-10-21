"""scripts/diffusion/phased_diffusion_search.py

Search for the best diffusion model hyperparameters using a two-phase grid
search over training steps, learning rate, number of diffusion timesteps,
and noise scheduler type.

Each candidate configuration is trained once and the result is cached in
memory so that configurations shared across phases are never retrained.
The best configuration (lowest score) from each phase is saved to a JSON
file and the overall best across all phases is written to best_phase.json.

Score (lower is better) combines:
    - latent_mean_abs     : deviation of generated latent means from zero
    - latent_std_abs_err  : deviation of generated latent stds from one

Phase 1: grid search over (steps, num_timesteps).
Phase 3: grid search over (lr, scheduler) using the best Phase 1 config.

Where the candidate values come from
    They are given by the run config (diffusion.search, passed as --search_grid; the
    starting values diffusion.fallback as --search_fallback). Nothing is built in here.
    The values used in the original setting (30000 steps, 3000 timesteps, lr 5e-5 / 1e-4,
    schedulers linear / cosine) have no documented origin in this repository. For reference,
    the Optuna search space of the TabDDPM tuning script (scripts/diffusion/tune_ddpm.py)
    is: steps {5000, 20000, 30000}, num_timesteps {100, 1000}, lr from 1e-5 to 3e-3 (log
    scale), batch size {256, 4096}. 30000 is the top of its steps range; 3000 timesteps is not
    in that space. An earlier version of this grid was larger (steps {10000, 30000},
    timesteps {1000, 3000}, lr also 2e-5) and was reduced in May 2026 without a recorded reason.

Module structure:
    1. DiffusionConfig       – dataclass holding one run's hyperparameters
    2. get_config_key()      – cache key for a DiffusionConfig
    3. _latent_stats()       – compute quality statistics on generated latents
    4. _score()              – aggregate quality statistics into a scalar score
    5. _run_config()         – train + sample one configuration
    6. _phase1_configs()     – generate Phase 1 candidate configurations
    7. _phase3_configs()     – generate Phase 3 candidate configurations
    8. _run_phase()          – run all configurations in one phase with caching
    9. main()                – CLI entry point
"""

import argparse
import json
import os
import sys
from dataclasses import dataclass, asdict
from typing import Iterable, List

import numpy as np
import pandas as pd
import torch

# from scripts.diffusion.sample import sample
# from scripts.diffusion.train import train
from sample import sample
from train import train

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "eval"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "joint_pipeline"))
from fidelity_eval import load_synthetic, load_typed_real, marginal_fidelity, structural_fidelity
from decode_joint_latents import decode_joint_latents
from scripts.utils.search_grid import SEARCH_KEYS, parse_search_fallback, parse_search_grid
from scripts.utils.utils_train import denoiser_params, latent_transform_config

GRID_KEYS = SEARCH_KEYS["diffusion"]


@dataclass
class DiffusionConfig:
    name: str
    steps: int
    lr: float
    num_timesteps: int
    scheduler: str
    sample_batch_size: int
    clip_low: float
    clip_high: float
    sample_cats: bool
    sample_ords: bool
    cat_temp: float
    ord_temp: float


config_cache = {}


def get_config_key(cfg: DiffusionConfig) -> tuple:
    """Generate a hashable cache key from the training-relevant fields of a DiffusionConfig.

    Only fields that affect training are included (steps, lr, num_timesteps,
    scheduler). Decoding fields (cat_temp, ord_temp, sample_*) are included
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


def _fidelity_stats(decoded_csv: str, processed_csv: str) -> dict:
    """Decoded-space fidelity of one candidate: mean categorical JSD, mean
    continuous Wasserstein, and the mixed-type Frobenius norm, computed with
    the same functions the pipeline is ultimately evaluated with
    (scripts/eval/fidelity_eval.py) against the real processed dataset.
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
    }


def _score(stats: dict, latent_weight: float) -> float:
    """
    Compute overall score for a diffusion configuration.

    Lower is better. Combines:
    - Statistical quality of generated latents (mean, std) — a cheap
      guardrail against a badly-calibrated latent space.
    - Decoded-space fidelity (mean JSD, mean Wasserstein, Frobenius norm)
      against real data, when available — this is the dominant term since
      it's what the pipeline is actually evaluated on.
    """
    stat_score = stats["latent_mean_abs"] + stats["latent_std_abs_err"]

    if "mean_jsd" in stats:
        fidelity_score = (
            stats["mean_jsd"] + stats["mean_wasserstein"] + stats["frobenius_norm_normalized"]
        )
        return fidelity_score + latent_weight * stat_score

    return stat_score


def _run_config(
    cfg: DiffusionConfig,
    args: argparse.Namespace,
    model_params: dict,
    T_dict: dict,
) -> dict:
    """Train and sample one diffusion configuration, then evaluate it.

    Skips training if model_ema.pt already exists in the run directory, and
    skips sampling if X_num_train.npy already exists. This makes the search
    resumable after interruption.

    Args:
        cfg (DiffusionConfig)       : Hyperparameters for this run.
        args (argparse.Namespace)   : Parsed CLI arguments (device, seed, etc.).
        model_params (dict)         : Architecture parameters forwarded to train().
        T_dict (dict)               : Tabular data processing parameters.

    Returns:
        dict: Merged result containing all DiffusionConfig fields, run_dir,
              latent statistics, and the scalar score.
    """
    run_dir = os.path.join(args.parent_root, cfg.name)
    os.makedirs(run_dir, exist_ok=True)

    cond_cardinalities = getattr(args, "cond_cardinalities", None)
    cond_npy = getattr(args, "cond_npy", None)
    model_type = "mlp_multicond" if cond_cardinalities else "mlp"
    run_model_params = dict(model_params)
    if model_type == "mlp_multicond":
        run_model_params["p_uncond"] = args.p_uncond

    # Check if model already exists (skip training if it does)
    model_path = os.path.join(run_dir, "model_ema.pt")
    if os.path.exists(model_path):
        print(f"  Model already exists at {model_path}, skipping training")
    else:
        train(
            parent_dir=run_dir,
            latent_npy=args.latent_npy,
            continuous_npy=args.continuous_npy,
            cond_npy=cond_npy,
            cond_cardinalities=cond_cardinalities,
            steps=cfg.steps,
            batch_size=args.batch_size,
            lr=cfg.lr,
            weight_decay=args.weight_decay,
            num_timesteps=cfg.num_timesteps,
            model_type=model_type,
            model_params=run_model_params,
            gaussian_loss_type=args.gaussian_loss_type,
            scheduler=cfg.scheduler,
            use_min_snr=args.use_min_snr,
            snr_gamma=args.snr_gamma,
            T_dict=T_dict,
            device=torch.device(args.device),
            seed=args.seed,
            gaussian_parametrization=args.gaussian_parametrization,
            correlation_weight=args.correlation_weight,
            latent_val_frac=args.val_fraction,
            latent_test_frac=args.test_fraction,
        )

    # Check if samples already exist (skip sampling if they do)
    latents_path = os.path.join(run_dir, "X_num_train.npy")
    if os.path.exists(latents_path):
        print(f"  Samples already exist at {latents_path}, skipping sampling")
    else:
        num_samples = args.num_samples
        if num_samples is None:
            if args.latent_npy and os.path.exists(args.latent_npy):
                num_samples = int(np.load(args.latent_npy, mmap_mode="r").shape[0])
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
            gaussian_loss_type=args.gaussian_loss_type,
            scheduler=cfg.scheduler,
            T_dict=sample_T_dict,
            clip_low=cfg.clip_low,
            clip_high=cfg.clip_high,
            device=torch.device(args.device),
            seed=args.seed,
            gaussian_parametrization=args.gaussian_parametrization,
            cfg_scale=args.cfg_scale if model_type == "mlp_multicond" else 1.0,
        )
    stats = _latent_stats(latents_path)

    # Decoded-space fidelity: reuse the same subprocess-isolated decode
    # pipeline the real run uses (decode_joint_latents.py needs both the
    # cat/ord and continuous VAEs at once, and the two codebases both define
    # a same-named `vae_tabular` module that can't be imported side-by-side
    # in this process — hence the subprocess isolation there).
    if args.joint_config_path and args.processed_csv and os.path.exists(args.joint_config_path):
        if not (args.vae_cat_metrics and args.vae_cont_metrics and args.vae_cat_model_dir and args.vae_cont_model_dir):
            raise ValueError("--joint_config_path needs --vae_cat_metrics, --vae_cont_metrics, "
                             "--vae_cat_model_dir and --vae_cont_model_dir")
        decoded_csv = os.path.join(run_dir, "synthetic_data_full.csv")
        if not os.path.exists(decoded_csv):
            decode_joint_latents(
                latents_joint_path=latents_path,
                joint_config_path=args.joint_config_path,
                vae_cat_metrics=args.vae_cat_metrics,
                vae_cont_metrics=args.vae_cont_metrics,
                vae_cat_model_dir=args.vae_cat_model_dir,
                vae_cont_model_dir=args.vae_cont_model_dir,
                out_csv=decoded_csv,
                processed_csv=args.processed_csv,
                seed=args.decode_seed,
                sample_cats=cfg.sample_cats,
                sample_ords=cfg.sample_ords,
                cat_temp=cfg.cat_temp,
                ord_temp=cfg.ord_temp,
            )
        stats.update(_fidelity_stats(decoded_csv, args.processed_csv))

    return {
        **asdict(cfg),
        "run_dir": run_dir,
        **stats,
        "score": _score(stats, args.score_latent_weight),
    }


def _phase1_configs(grid: dict, fallback: dict, sampling: dict) -> List[DiffusionConfig]:
    """Generate Phase 1 candidate configurations.

    Performs a grid search over (steps, num_timesteps) to find the best
    combination of training length and diffusion schedule granularity.
    The settings not searched yet (lr, scheduler) come from the fallback values.

    Args:
        grid (dict)     : Candidate values per setting (--search_grid).
        fallback (dict) : One value per setting (--search_fallback).
        sampling (dict) : Sampling and decoding settings of the run config (same for every candidate).

    Returns:
        list[DiffusionConfig]: One config per (steps, num_timesteps) pair.
    """
    configs = []
    for steps in grid["steps"]:
        for num_timesteps in grid["num_timesteps"]:
            name = f"p1_s{steps}_t{num_timesteps}"
            configs.append(
                DiffusionConfig(
                    name=name,
                    steps=steps,
                    lr=fallback["lr"],
                    num_timesteps=num_timesteps,
                    scheduler=fallback["scheduler"],
                    **sampling,
                )
            )
    return configs


def _phase3_configs(best: DiffusionConfig, grid: dict) -> List[DiffusionConfig]:
    """Generate Phase 3 candidate configurations.

    Performs a grid search over (lr, scheduler) while keeping the best
    (steps, num_timesteps) found in Phase 1 fixed.

    Args:
        best (DiffusionConfig): Best configuration from Phase 1.
        grid (dict)           : Candidate values per setting (--search_grid).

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
    name: str, configs: Iterable[DiffusionConfig], args, model_params, T_dict
) -> List[dict]:
    """Run one search phase with caching support.

    For each configuration:
      - If the config is already in config_cache, skip training and reuse
        the cached result.
      - Otherwise, train and sample, then cache the result.

    Args:
        name: Phase identifier ("1", "2", "3").
        configs: Configurations to evaluate.
        args: CLI arguments.
        model_params: Model architecture parameters.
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
        result = _run_config(cfg, args, model_params, T_dict)

        # Cache the result
        config_cache[config_key] = result
        results.append(result)
        print(f"  Score: {result['score']:.4f} (cached for future phases)")

    return results


def main() -> None:
    """CLI entry point for the phased diffusion hyperparameter search.

    Parses command-line arguments, runs the requested phases in order, saves
    per-phase best configs as JSON, and writes the overall best config to
    best_phase.json in the parent_root directory. Also saves a CSV of all
    evaluated configurations for analysis.

    Inputs (CLI args):
        --latent_npy                : Joint latent vectors (.npy) to train on.
        --parent_root               : Directory where all run subdirs are created.
        --phases                    : Comma-separated list of phases to run (phase1, phase3).
        --cond_npy                  : Optional conditioning matrix for CFG diffusion.
        --cond_cardinalities_json   : JSON with cardinalities for conditioning columns.

    Outputs:
        {parent_root}/best_phase1.json        : Best config from Phase 1.
        {parent_root}/best_phase3.json        : Best config from Phase 3.
        {parent_root}/best_phase.json         : Overall best config across all phases.
        {parent_root}/diffusion_search_results.csv : All evaluated configurations.
    """
    p = argparse.ArgumentParser()
    p.add_argument(
        "--best_vae_json", default=None, help="JSON with best VAE run (latents_file)."
    )
    p.add_argument("--latent_npy", required=True)
    p.add_argument("--parent_root", required=True)
    # Training and sampling settings: all required. In the pipeline they come from the run config, the
    # same values as in the final run (run_diffusion.py), so the search judges the recipe that is used.
    p.add_argument("--batch_size", type=int, required=True)
    p.add_argument("--weight_decay", type=float, required=True)
    p.add_argument("--gaussian_loss_type", required=True, choices=["mse", "kl"])
    p.add_argument("--gaussian_parametrization", required=True, choices=["eps", "x0"])
    p.add_argument(
        "--use_min_snr",
        action="store_true",
    )
    p.add_argument("--snr_gamma", type=float, required=True)
    p.add_argument("--correlation_weight", type=float, required=True)
    p.add_argument("--cfg_scale", type=float, required=True)
    p.add_argument("--p_uncond", type=float, required=True)
    p.add_argument("--hidden_layers", type=int, nargs="+", required=True)
    p.add_argument("--dropout", type=float, required=True)
    p.add_argument("--device", default=("cuda" if torch.cuda.is_available() else "cpu"))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--val_fraction", type=float, required=True)
    p.add_argument("--test_fraction", type=float, required=True)
    p.add_argument("--sample_batch_size", type=int, required=True)
    p.add_argument("--clip_low", type=float, required=True)
    p.add_argument("--clip_high", type=float, required=True)
    p.add_argument("--sample_cats", action="store_true", help="Decoding: sample categories (else argmax)")
    p.add_argument("--sample_ords", action="store_true", help="Decoding: sample ordinal levels (else argmax)")
    p.add_argument("--cat_temp", type=float, required=True, help="Decoding: temperature of categorical sampling")
    p.add_argument("--ord_temp", type=float, required=True, help="Decoding: temperature of ordinal sampling")
    p.add_argument("--decode_seed", type=int, required=True, help="Decoding: random seed of the sampling")
    p.add_argument("--score_latent_weight", type=float, required=True,
                   help="Weight of the latent statistics in the score (the decoded fidelity has weight 1)")
    p.add_argument("--phases", default="phase1,phase3")
    p.add_argument(
        "--search_grid",
        required=True,
        help="JSON object: the candidate values searched for each setting, e.g. "
        '{"steps": [30000], "num_timesteps": [3000], "lr": [5e-5, 1e-4], "scheduler": ["linear", "cosine"]}. '
        "One value fixes the setting. Keys: " + ", ".join(GRID_KEYS),
    )
    p.add_argument(
        "--search_fallback",
        required=True,
        help="JSON object: one value per setting (same keys as --search_grid), used for the "
        "settings phase 1 does not search and, if phase 1 is skipped, as its result.",
    )
    p.add_argument("--num_samples", type=int, default=None)
    p.add_argument(
        "--vae_checkpoint",
        default=None,
        help="Path to VAE checkpoint for reconstruction evaluation",
    )
    p.add_argument(
        "--processed_csv",
        default=None,
        help="Path to preprocessed CSV for reconstruction evaluation",
    )
    p.add_argument(
        "--joint_config_path",
        default=None,
        help="Path to joint_config.json (from encode_joint_latents.py). Required, "
             "together with --processed_csv, to score candidates on decoded-space "
             "fidelity (JSD/Wasserstein/Frobenius) instead of latent stats alone.",
    )
    p.add_argument(
        "--vae_cat_metrics",
        default=None,
        help="Metrics CSV for the cat/ord VAE (required with --joint_config_path)",
    )
    p.add_argument(
        "--vae_cont_metrics",
        default=None,
        help="Metrics CSV for the continuous VAE (required with --joint_config_path)",
    )
    p.add_argument(
        "--vae_cat_model_dir",
        default=None,
        help="Directory containing cat/ord VAE checkpoints (required with --joint_config_path)",
    )
    p.add_argument(
        "--vae_cont_model_dir",
        default=None,
        help="Directory containing continuous VAE checkpoints (required with --joint_config_path)",
    )
    p.add_argument(
        "--cond_npy",
        default=None,
        help="Path to conditioning array .npy (multi-conditional diffusion)",
    )
    p.add_argument(
        "--cond_cardinalities_json",
        default=None,
        help="Path to JSON with conditioning cardinalities",
    )
    args = p.parse_args()
    grid = parse_search_grid(args.search_grid, p, GRID_KEYS)
    fallback = parse_search_fallback(args.search_fallback, p, GRID_KEYS, allow_text=True)

    if args.best_vae_json:
        with open(args.best_vae_json, "r", encoding="utf-8") as f:
            best_vae = json.load(f)
        best_latents = best_vae.get("latents_file")
        if not best_latents:
            raise ValueError("best_vae_json must include 'latents_file'.")
        args.latent_npy = best_latents

        # Get continuous variables path from JSON
        args.continuous_npy = best_vae.get("continuous_npy", None)
        if args.continuous_npy:
            print(f"[INFO] Using continuous variables from: {args.continuous_npy}")

        # Get VAE checkpoint for reconstruction evaluation
        if not args.vae_checkpoint:
            checkpoint_file = best_vae.get("checkpoint_file")
            if checkpoint_file:
                # Construct full path (checkpoint is in exp/vae/)
                args.vae_checkpoint = os.path.join("exp/vae", checkpoint_file)
                print(
                    f"[INFO] Using VAE checkpoint for reconstruction eval: {args.vae_checkpoint}"
                )
    else:
        args.continuous_npy = None

    if args.cond_cardinalities_json:
        with open(args.cond_cardinalities_json, "r") as f:
            cond_cfg = json.load(f)
        args.cond_cardinalities = cond_cfg["cardinalities"]
    else:
        args.cond_cardinalities = None

    model_params = denoiser_params(args.hidden_layers, args.dropout)
    T_dict = latent_transform_config(args.seed)

    # sampling and decoding settings: the same for every candidate
    sampling = {
        "sample_batch_size": args.sample_batch_size,
        "clip_low": args.clip_low,
        "clip_high": args.clip_high,
        "sample_cats": args.sample_cats,
        "sample_ords": args.sample_ords,
        "cat_temp": args.cat_temp,
        "ord_temp": args.ord_temp,
    }

    phases = {p.strip() for p in args.phases.split(",") if p.strip()}
    os.makedirs(args.parent_root, exist_ok=True)

    results = []

    if "phase1" in phases:
        phase1_results = _run_phase("1", _phase1_configs(grid, fallback, sampling), args, model_params, T_dict)
        results.extend(phase1_results)
        best_p1 = min(phase1_results, key=lambda r: r["score"])
        with open(
            os.path.join(args.parent_root, "best_phase1.json"), "w", encoding="utf-8"
        ) as f:
            json.dump(best_p1, f, indent=2)
    else:
        best_p1 = {
            "name": "p1_default",
            "steps": fallback["steps"],
            "lr": fallback["lr"],
            "num_timesteps": fallback["num_timesteps"],
            "scheduler": fallback["scheduler"],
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
            "3", _phase3_configs(best_cfg, grid), args, model_params, T_dict
        )
        results.extend(phase3_results)
        best_p3 = min(phase3_results, key=lambda r: r["score"])
        with open(
            os.path.join(args.parent_root, "best_phase3.json"), "w", encoding="utf-8"
        ) as f:
            json.dump(best_p3, f, indent=2)

    if results:
        pd.DataFrame(results).to_csv(
            os.path.join(args.parent_root, "diffusion_search_results.csv"), index=False
        )

        # Save overall best configuration across all phases
        best_overall = min(results, key=lambda r: r["score"])
        with open(
            os.path.join(args.parent_root, "best_phase.json"), "w", encoding="utf-8"
        ) as f:
            json.dump(best_overall, f, indent=2)
        print(f"\n[SUMMARY] Best overall configuration saved to best_phase.json")
        print(f"  Score: {best_overall['score']:.4f}")
        print(f"  Config: {best_overall['name']}")


if __name__ == "__main__":
    main()
