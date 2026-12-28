"""deepsynth/diffusion/run.py

Train a diffusion model on joint VAE latents and sample new synthetic latents
from it. Supports conditional generation via Classifier-Free Guidance (CFG)
when conditioning variables (social / demographic) are provided.

The latent space is assumed to be already normalized (mean ≈ 0, std ≈ 1)
by the encoding step (deepsynth/fusion/encode.py), so no whitening is applied here.

Pipeline:
    joint latents (.npy) [+ optional conditioning matrix (.npy)]
        → diffusion training (Gaussian multinomial diffusion, x0 or eps parametrization)
        → EMA model checkpoint (model_ema.pt)
        → diffusion sampling with CFG
        → synthetic latents (X_num_train.npy in parent_dir)

Module structure:
    1. run_diffusion(cfg, experiment) – the step: trains, then samples (called by run_pipeline.py)
    2. run alone: python -m deepsynth.diffusion.run --config <config> --experiment <experiment folder>
"""

import json
import os

import numpy as np
import torch

from deepsynth.diffusion.sample import sample as sample_diffusion
from deepsynth.diffusion.train import train
from deepsynth.diffusion.tail_weighting import sampling_weights
from deepsynth.diffusion.utils import denoiser_params, latent_transform_config
from deepsynth.config import Config
from deepsynth.experiment import Experiment, run_from_command_line


def searched_hidden_layers(best_diff: dict, fallback: list[int], source: str) -> list[int]:
    """The denoiser widths chosen by the search.

    Args:
        best_diff (dict): The search result (best_phase.json).
        fallback (list[int]): diffusion.fallback.hidden_layers, for a result written before the width was searched.
        source (str): The result's path, for the messages.

    Returns:
        list[int]: The layer widths.

    Raises:
        ValueError: If the result gives widths that are not a non-empty list of integers >= 1.
    """
    if "hidden_layers" not in best_diff:
        print(f"[INFO] {source} has no hidden_layers (written before the denoiser width was searched): "
              f"using diffusion.fallback.hidden_layers {fallback}")
        return list(fallback)
    widths = best_diff["hidden_layers"]
    if not (isinstance(widths, list) and widths
            and all(isinstance(w, int) and not isinstance(w, bool) and w >= 1 for w in widths)):
        raise ValueError(f"{source}: hidden_layers must be a non-empty list of integers >= 1, got {widths!r}")
    return list(widths)


def run_diffusion(cfg: Config, experiment: Experiment) -> None:
    """Train the diffusion model on the joint latents, then generate the synthetic latents.

    The searched settings (steps, lr, num_timesteps, scheduler, hidden_layers) are read from the search result
    (best_phase.json); every other setting is the same as in the search. A search result written before the
    denoiser width was searched has no hidden_layers: such a search trained every candidate with the width now
    in diffusion.fallback.hidden_layers, which is used (and said). With conditioning, the
    multi-conditional denoiser is used and sampling uses classifier-free guidance.

    Args:
        cfg (Config): The run config (diffusion).
        experiment (Experiment): The experiment folder (reads the joint latents, the conditions and the
            search result; writes the model and the generated latents in diffusion/run/).

    Raises:
        ValueError: If the search result lacks a searched setting.
    """
    diff = cfg.diffusion
    latent_npy = experiment.joint_latents
    best_diffusion_json = experiment.diffusion_best
    parent_dir = experiment.diffusion_run_dir
    num_samples = diff.num_samples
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
    cond_npy = experiment.cond_npy
    cond_cardinalities_json = experiment.cond_cardinalities

    if num_samples != "real" and not (isinstance(num_samples, int) and not isinstance(num_samples, bool)
                                      and num_samples >= 1):
        raise ValueError(f'num_samples must be an integer >= 1 or "real", got {num_samples!r}')
    device = "cuda" if torch.cuda.is_available() else "cpu"

    with open(best_diffusion_json, "r", encoding="utf-8") as f:
        best_diff = json.load(f)
    # only the searched settings are read from the search result
    searched = {}
    for key, cast in (("steps", int), ("lr", float), ("num_timesteps", int), ("scheduler", str)):
        if key in best_diff:
            searched[key] = cast(best_diff[key])
    missing = [k for k in ("steps", "lr", "num_timesteps", "scheduler") if k not in searched]
    if missing:
        raise ValueError(f"{best_diffusion_json} does not give {missing}")
    steps, lr = searched["steps"], searched["lr"]
    num_timesteps, scheduler = searched["num_timesteps"], searched["scheduler"]
    hidden_layers = searched_hidden_layers(best_diff, list(diff.fallback.hidden_layers), best_diffusion_json)

    os.makedirs(parent_dir, exist_ok=True)

    # No whitening: the latents are already normalized by the encoding step (deepsynth/fusion/encode.py).

    # If conditioning is provided, switch to the multi-cond backbone.
    cond_cardinalities = None
    model_type = "mlp"
    if cond_npy is not None:
        if cond_cardinalities_json is None:
            raise ValueError("cond_cardinalities_json is required when cond_npy is set")
        with open(cond_cardinalities_json, "r", encoding="utf-8") as f:
            cond_cfg = json.load(f)
        cond_cardinalities = cond_cfg["cardinalities"]
        model_type = "mlp_multicond"
        print(
            f"[INFO] Multi-conditional diffusion enabled on columns "
            f"{cond_cfg.get('columns')} (cardinalities={cond_cardinalities})"
        )

    model_params = denoiser_params(hidden_layers, dropout)
    if model_type == "mlp_multicond":
        model_params["p_uncond"] = p_uncond

    T_dict = latent_transform_config(seed)

    train(
        parent_dir=parent_dir,
        latent_npy=latent_npy,
        continuous_npy=None,
        cond_npy=cond_npy,
        cond_cardinalities=cond_cardinalities,
        steps=steps,
        lr=lr,
        weight_decay=weight_decay,
        batch_size=batch_size,
        model_type=model_type,
        model_params=model_params,
        num_timesteps=num_timesteps,
        gaussian_loss_type=gaussian_loss_type,
        gaussian_parametrization=gaussian_parametrization,
        scheduler=scheduler,
        use_min_snr=use_min_snr,
        snr_gamma=snr_gamma,
        T_dict=T_dict,
        device=torch.device(device),
        seed=seed,
        correlation_weight=correlation_weight,
        latent_val_frac=val_fraction,
        latent_test_frac=test_fraction,
        sample_weights=sampling_weights(diff.tail_weighting, experiment.dataset_csv, experiment.metadata_json),
    )

    model_path = os.path.join(parent_dir, "model_ema.pt")
    real_data_path = os.path.join(parent_dir, "vae_latents_dataset")

    # num_samples: a number, or "real" = as many synthetic patients as real ones
    num_samples = None if num_samples == "real" else int(num_samples)
    if num_samples is None:
        if latent_npy is not None and os.path.exists(latent_npy):
            num_samples = int(np.load(latent_npy, mmap_mode="r").shape[0])
        else:
            x_num_path = os.path.join(real_data_path, "X_num_train.npy")
            x_cat_path = os.path.join(real_data_path, "X_cat_train.npy")
            if os.path.exists(x_num_path):
                num_samples = int(np.load(x_num_path, mmap_mode="r").shape[0])
            elif os.path.exists(x_cat_path):
                num_samples = int(np.load(x_cat_path, mmap_mode="r").shape[0])
            else:
                raise ValueError(
                    "num_samples is required when no dataset arrays are found."
                )

    sample_model_params = dict(model_params)
    sample_T_dict = dict(T_dict)
    if model_type == "mlp_multicond":
        sample_model_params["cond_cardinalities"] = cond_cardinalities
        # Disable y normalization at load time (would corrupt int indices)
        sample_T_dict["y_policy"] = None
        sample_model_params["p_uncond"] = 0.0  # no dropout at sampling time

    sample_diffusion(
        parent_dir=parent_dir,
        real_data_path=real_data_path,
        batch_size=sample_batch_size,
        num_samples=num_samples,
        model_type=model_type,
        model_params=sample_model_params,
        model_path=model_path,
        num_timesteps=num_timesteps,
        gaussian_loss_type=gaussian_loss_type,
        gaussian_parametrization=gaussian_parametrization,
        scheduler=scheduler,
        T_dict=sample_T_dict,
        clip_low=clip_low,
        clip_high=clip_high,
        device=torch.device(device),
        seed=seed,
        correlation_restore=False,
        original_latents_path=None,
        cfg_scale=cfg_scale if model_type == "mlp_multicond" else 1.0,
    )


if __name__ == "__main__":
    run_from_command_line(run_diffusion)
