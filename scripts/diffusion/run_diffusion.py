"""scripts/diffusion/run_diffusion.py

Train a diffusion model on joint VAE latents and sample new synthetic latents
from it. Supports conditional generation via Classifier-Free Guidance (CFG)
when conditioning variables (social / demographic) are provided.

The latent space is assumed to be already normalized (mean ≈ 0, std ≈ 1)
by encode_joint_latents.py, so no whitening is applied here.

Pipeline:
    joint latents (.npy) [+ optional conditioning matrix (.npy)]
        → diffusion training (Gaussian multinomial diffusion, x0 or eps parametrization)
        → EMA model checkpoint (model_ema.pt)
        → diffusion sampling with CFG
        → synthetic latents (X_num_train.npy in parent_dir)

Module structure:
    1. main() – CLI entry point: parses args, trains, and samples.
"""

import argparse
import json
import os

import numpy as np
import torch

from scripts.diffusion.sample import sample as sample_diffusion
from scripts.diffusion.train import train


def main():
    """CLI entry point for diffusion training and sampling.

    Reads hyperparameters from CLI (or overrides them from best_diffusion_json),
    optionally loads conditioning cardinalities from a JSON file, then:
      - Trains a Gaussian diffusion model on the joint latent vectors unless
        --skip_train is set (in which case it reuses an existing model_ema.pt).
      - Samples num_samples new latent vectors from the trained model using
        Classifier-Free Guidance when conditioning is provided.

    The number of samples defaults to the size of the real latent dataset so
    the synthetic dataset matches the real one in size.

    Inputs (CLI args):
        --latent_npy              : Joint latent vectors to train on (.npy).
        --best_diffusion_json     : Optional JSON with best hyperparameters
                                    (overrides steps, lr, num_timesteps, scheduler).
        --parent_dir              : Directory for model checkpoints and outputs.
        --cond_npy                : Optional conditioning matrix for CFG.
        --cond_cardinalities_json : JSON with cardinalities for conditioning columns.
        --skip_train              : Skip training and use existing model_ema.pt.
        --cfg_scale               : CFG guidance scale at sampling (1.0 = no guidance).

    Outputs:
        {parent_dir}/model_ema.pt        : Trained EMA diffusion model checkpoint.
        {parent_dir}/X_num_train.npy     : Sampled synthetic latent vectors.
    """
    p = argparse.ArgumentParser()
    p.add_argument(
        "--best_vae_json", default=None, help="JSON with best VAE run (latents_file)."
    )
    p.add_argument(
        "--best_diffusion_json", default=None, help="JSON with best diffusion params."
    )
    p.add_argument("--latent_npy", required=True)
    p.add_argument(
        "--continuous_npy",
        default=None,
        help="Path to continuous variables .npy to concatenate with latents",
    )
    p.add_argument("--parent_dir", required=True)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--num_timesteps", type=int, default=2000)
    p.add_argument("--scheduler", default="linear")
    p.add_argument("--gaussian_loss_type", default="mse")
    p.add_argument("--gaussian_parametrization", default="eps", choices=["eps", "x0"])
    p.add_argument(
        "--use_min_snr",
        action="store_true",
    )
    p.add_argument(
        "--snr_gamma",
        type=float,
        default=5.0,
    )
    p.add_argument("--device", default=("cuda" if torch.cuda.is_available() else "cpu"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--real_data_path", default=None, help="Prepared dataset folder (only needed without --latent_npy)")
    p.add_argument("--sample", action="store_true", default=True)
    p.add_argument("--no-sample", action="store_false", dest="sample")
    p.add_argument("--skip_train", action="store_true", default=False,
                   help="Skip training and only run sampling (model_ema.pt must already exist)")
    p.add_argument("--num_samples", type=int, default=None)
    p.add_argument("--match_real_size", action="store_true", default=True)
    p.add_argument("--no-match_real_size", action="store_false", dest="match_real_size")
    p.add_argument("--sample_batch_size", type=int, default=2000)
    p.add_argument("--model_path", default=None)
    p.add_argument("--clip_low", type=float, default=-4.0)
    p.add_argument("--clip_high", type=float, default=4.0)
    p.add_argument(
        "--correlation_weight",
        type=float,
        default=0.0,
        help="Weight for correlation regularization during diffusion training",
    )
    p.add_argument(
        "--correlation_restore",
        action="store_true",
        help="Enable correlation restoration post-processing after sampling",
    )
    p.add_argument(
        "--cond_npy",
        default=None,
        help="Path to (N, n_cond) int conditioning matrix aligned with latents.",
    )
    p.add_argument(
        "--cond_cardinalities_json",
        default=None,
        help="JSON file produced by prepare_conditions.py listing cardinalities.",
    )
    p.add_argument(
        "--cfg_scale",
        type=float,
        default=3.0,
        help="Classifier-Free Guidance scale at sampling. 1.0 = no guidance.",
    )
    p.add_argument(
        "--p_uncond",
        type=float,
        default=0.15,
        help="Probability of dropping conditioning during training (CFG dropout).",
    )
    args = p.parse_args()

    if args.best_vae_json:
        with open(args.best_vae_json, "r", encoding="utf-8") as f:
            best_vae = json.load(f)
        best_latents = best_vae.get("latents_file")
        if not best_latents:
            raise ValueError("best_vae_json must include 'latents_file'.")
        args.latent_npy = best_latents

        # Get continuous variables path from JSON
        continuous_npy = best_vae.get("continuous_npy", None)
        if continuous_npy and os.path.exists(continuous_npy):
            args.continuous_npy = continuous_npy
            print(f"[INFO] Using continuous variables from: {args.continuous_npy}")

    if args.best_diffusion_json:
        with open(args.best_diffusion_json, "r", encoding="utf-8") as f:
            best_diff = json.load(f)
        if "steps" in best_diff:
            args.steps = int(best_diff["steps"])
        if "lr" in best_diff:
            args.lr = float(best_diff["lr"])
        if "num_timesteps" in best_diff:
            args.num_timesteps = int(best_diff["num_timesteps"])
        if "scheduler" in best_diff:
            args.scheduler = str(best_diff["scheduler"])
        if "clip_low" in best_diff:
            args.clip_low = float(best_diff["clip_low"])
        if "clip_high" in best_diff:
            args.clip_high = float(best_diff["clip_high"])
        if "sample_batch_size" in best_diff:
            args.sample_batch_size = int(best_diff["sample_batch_size"])

    os.makedirs(args.parent_dir, exist_ok=True)

    # Skip whitening - latents are already normalized in encode_joint_latents.py
    # The whitening was destroying the normalization and causing wrong stats
    # raw_latents = np.load(args.latent_npy)  # (N, d)
    # cov = np.cov(raw_latents, rowvar=False)  # (d, d)
    # eigvals, eigvecs = np.linalg.eigh(cov)
    # eigvals = np.clip(eigvals, 1e-8, None)
    # sigma_inv_sqrt = eigvecs @ np.diag(eigvals**-0.5) @ eigvecs.T
    # np.save(os.path.join(args.parent_dir, "sigma_inv_sqrt.npy"), sigma_inv_sqrt)
    # whitened_latents = raw_latents @ sigma_inv_sqrt.T
    # whitened_path = os.path.join(args.parent_dir, "whitened_latents.npy")
    # np.save(whitened_path, whitened_latents)
    # args.latent_npy = whitened_path

    # If conditioning is provided, switch to the multi-cond backbone.
    cond_cardinalities = None
    model_type = "mlp"
    if args.cond_npy is not None:
        if args.cond_cardinalities_json is None:
            raise ValueError(
                "--cond_cardinalities_json is required when --cond_npy is set"
            )
        with open(args.cond_cardinalities_json, "r", encoding="utf-8") as f:
            cond_cfg = json.load(f)
        cond_cardinalities = cond_cfg["cardinalities"]
        model_type = "mlp_multicond"
        print(
            f"[INFO] Multi-conditional diffusion enabled on columns "
            f"{cond_cfg.get('columns')} (cardinalities={cond_cardinalities})"
        )

    model_params = {
        "num_classes": 0,
        "is_y_cond": True,
        "rtdl_params": {
            "d_layers": [256, 256],
            "dropout": 0.0,
        },
    }
    if model_type == "mlp_multicond":
        model_params["p_uncond"] = args.p_uncond

    T_dict = {
        "seed": args.seed,
        "normalization": None,
        "num_nan_policy": None,
        "cat_nan_policy": None,
        "cat_min_frequency": None,
        "cat_encoding": None,
        "y_policy": "default",
    }

    if args.skip_train:
        print("[INFO] --skip_train: skipping training, using existing model_ema.pt")
    else:
        train(
            parent_dir=args.parent_dir,
            latent_npy=args.latent_npy,
            continuous_npy=args.continuous_npy,
            cond_npy=args.cond_npy,
            cond_cardinalities=cond_cardinalities,
            steps=args.steps,
            lr=args.lr,
            weight_decay=args.weight_decay,
            batch_size=args.batch_size,
            model_type=model_type,
            model_params=model_params,
            num_timesteps=args.num_timesteps,
            gaussian_loss_type=args.gaussian_loss_type,
            gaussian_parametrization=args.gaussian_parametrization,
            scheduler=args.scheduler,
            use_min_snr=args.use_min_snr,
            snr_gamma=args.snr_gamma,
            T_dict=T_dict,
            device=torch.device(args.device),
            seed=args.seed,
            correlation_weight=args.correlation_weight,
        )

    if args.sample:
        model_path = args.model_path or os.path.join(args.parent_dir, "model_ema.pt")
        if args.latent_npy is not None:
            real_data_path = os.path.join(args.parent_dir, "vae_latents_dataset")
        else:
            if args.real_data_path is None:
                raise ValueError("--real_data_path is required when --latent_npy is not given")
            real_data_path = args.real_data_path

        num_samples = args.num_samples
        if args.match_real_size or num_samples is None:
            if args.latent_npy is not None and os.path.exists(args.latent_npy):
                num_samples = int(np.load(args.latent_npy, mmap_mode="r").shape[0])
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
            parent_dir=args.parent_dir,
            real_data_path=real_data_path,
            batch_size=args.sample_batch_size,
            num_samples=num_samples,
            model_type=model_type,
            model_params=sample_model_params,
            model_path=model_path,
            num_timesteps=args.num_timesteps,
            gaussian_loss_type=args.gaussian_loss_type,
            gaussian_parametrization=args.gaussian_parametrization,
            scheduler=args.scheduler,
            T_dict=sample_T_dict,
            clip_low=args.clip_low,
            clip_high=args.clip_high,
            device=torch.device(args.device),
            seed=args.seed,
            correlation_restore=args.correlation_restore,
            original_latents_path=args.latent_npy if args.correlation_restore else None,
            cfg_scale=args.cfg_scale if model_type == "mlp_multicond" else 1.0,
        )


if __name__ == "__main__":
    main()
