"""deepsynth/fusion/encode.py

Encode categorical/ordinal and continuous data separately with their own
pre-trained VAEs, then concatenate the latent vectors into a single joint
representation for downstream diffusion model training.

Pipeline:
    metrics CSVs (cat + cont)
        → select_best_run()           – the same best run per VAE as every other stage
        → copy latents_{cat,cont}.npy
        → (optional) CrossAttentionFusion
        → np.concatenate
        → latents_joint.npy + joint_config.json

Module structure:
    1. encode_joint_latents()   – full encoding + fusion pipeline
    2. copy_latents(), encode_baseline(), encode_with_fusion() – the three steps; run alone: python -m deepsynth.fusion.encode <step> --config <config> --experiment <experiment folder>
(The run selection is deepsynth/utils/vae_runs.py.)
"""

import json
import os
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch


from deepsynth.fusion.cross_attention import CrossAttentionFusion
from deepsynth.utils.vae_runs import checkpoint_of, select_best_run
from deepsynth.config import Config
from deepsynth.experiment import Experiment, run_from_command_line


# Full encoding and fusion pipeline


def encode_joint_latents(
    *,
    vae_cat_metrics: str,
    vae_cont_metrics: str,
    vae_cat_model_dir: str,
    vae_cont_model_dir: str,
    out_dir: str,
    use_cross_attention: bool,
    fusion_checkpoint: str | None,
    no_normalize: bool = False,
) -> np.ndarray:
    """Combine cat/ord and continuous VAE latents into a joint representation.

    The function reuses the .npy latent files already produced by each VAE's
    training run.  The two arrays are then either concatenated directly or
    first passed through a LatentFusion module (MLP-based fusion) to learn
    non-linear interactions between the two modalities.

    Steps:
        1. Select the best run of each VAE (select_best_run, shared by every stage).
        2. Copy the corresponding latent arrays into out_dir.
        3. Load both arrays and verify they have the same number of samples.
        4. Normalize latents to mean=0, std=1 for diffusion training.
        5. Optionally apply LatentFusion (MLP-based cross-modal fusion).
        6. Concatenate and save the joint latents + a config JSON.

    Args:
        vae_cat_metrics (str)     : Path to VAE cat/ord metrics CSV.
        vae_cont_metrics (str)    : Path to VAE continuous metrics CSV.
        vae_cat_model_dir (str)   : Folder of the trained cat/ord VAE runs.
        vae_cont_model_dir (str)  : Folder of the trained continuous VAE runs.
        out_dir (str)             : Output directory for joint latents.
        use_cross_attention (bool): If True, apply the trained LatentFusion before concatenation.
        fusion_checkpoint (str | None): Trained fusion checkpoint (required when
                                    use_cross_attention is True, else None).
        no_normalize (bool)       : Keep the raw VAE latents (no per-dimension normalization).

    Returns:
        np.ndarray: The joint latents (also saved to out_dir/latents_joint.npy, with
        out_dir/joint_config.json).
    Output files written to out_dir:
        latents_cat.npy   : Categorical/ordinal latents (N, z_dim_cat).
        latents_cont.npy  : Continuous latents (N, z_dim_cont).
        latents_joint.npy : Final concatenated latents (N, z_dim_joint).
        joint_config.json : Metadata (dimensions, checkpoint paths, fusion cfg).

    Raises:
        ValueError: If the two latent arrays have different numbers of samples.
    """
    os.makedirs(out_dir, exist_ok=True)

    print("ENCODING AND JOINT LATENTS")

    # Step 1: pick the best checkpoint for each VAE
    print("\n[1/5] Best runs selection")
    cat_run, cat_latents_file = select_best_run(vae_cat_metrics)
    vae_cat_checkpoint = checkpoint_of(cat_run, vae_cat_model_dir)
    cont_run, cont_latents_file = select_best_run(vae_cont_metrics)
    vae_cont_checkpoint = checkpoint_of(cont_run, vae_cont_model_dir)
    print(f"  VAE cat/ord run: {cat_run}  ({vae_cat_checkpoint})")
    print(f"  VAE continuous run: {cont_run}  ({vae_cont_checkpoint})")

    # Step 2: copy the pre-computed latent arrays into out_dir
    print("\n[2/5] Copy cat/ord latents")
    shutil.copy(cat_latents_file, f"{out_dir}/latents_cat.npy")
    print(f"  ✓ {cat_latents_file} → {out_dir}/latents_cat.npy")

    print("\n[3/5] Copy continuous latents")
    shutil.copy(cont_latents_file, f"{out_dir}/latents_cont.npy")
    print(f"  ✓ {cont_latents_file} → {out_dir}/latents_cont.npy")

    # Step 3: load arrays and sanity-check sample count
    print("\n[4/5] Load latents")
    latents_cat_arr = np.load(f"{out_dir}/latents_cat.npy")
    latents_cont_arr = np.load(f"{out_dir}/latents_cont.npy")

    if latents_cat_arr.shape[0] != latents_cont_arr.shape[0]:
        raise ValueError(
            f"Mismatch: cat has {latents_cat_arr.shape[0]} samples, "
            f"cont has {latents_cont_arr.shape[0]} samples"
        )

    print(f"  Cat/Ord  : {latents_cat_arr.shape}")
    print(f"  Continue : {latents_cont_arr.shape}")

    # Step 4: Normalize latents for diffusion training (unless --no_normalize)
    if no_normalize:
        print("\n[4/5] Skipping normalization (using raw VAE latents)")
        latents_cat_norm = latents_cat_arr
        latents_cont_norm = latents_cont_arr
        cat_mean = np.zeros_like(latents_cat_arr.mean(axis=0))
        cat_std = np.ones_like(latents_cat_arr.std(axis=0))
        cont_mean = np.zeros_like(latents_cont_arr.mean(axis=0))
        cont_std = np.ones_like(latents_cont_arr.std(axis=0))
        print(
            f"  Cat  : mean={latents_cat_norm.mean():.4f}, std={latents_cat_norm.std():.4f}"
        )
        print(
            f"  Cont : mean={latents_cont_norm.mean():.4f}, std={latents_cont_norm.std():.4f}"
        )
    else:
        print("\n[4/5] Normalizing latents for diffusion")
        cat_mean = latents_cat_arr.mean(axis=0)
        cat_std = latents_cat_arr.std(axis=0)
        cont_mean = latents_cont_arr.mean(axis=0)
        cont_std = latents_cont_arr.std(axis=0)

        # Avoid division by zero
        cat_std = np.where(cat_std < 1e-8, 1.0, cat_std)
        cont_std = np.where(cont_std < 1e-8, 1.0, cont_std)

        latents_cat_norm = (latents_cat_arr - cat_mean) / cat_std
        latents_cont_norm = (latents_cont_arr - cont_mean) / cont_std

        print(
            f"  Cat  : mean={latents_cat_norm.mean():.4f}, std={latents_cat_norm.std():.4f}"
        )
        print(
            f"  Cont : mean={latents_cont_norm.mean():.4f}, std={latents_cont_norm.std():.4f}"
        )

    # Step 5: with or without fusion
    if use_cross_attention:
        # LatentFusion learns non-linear interactions between cat and cont latents
        print("\n[5/5] Applying latent fusion")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Convert to tensors (use normalized latents)
        z_cat = torch.from_numpy(latents_cat_norm).float().to(device)
        z_cont = torch.from_numpy(latents_cont_norm).float().to(device)

        # Instantiate the fusion module with the correct input dimensions
        d_cat = z_cat.shape[1]
        d_cont = z_cont.shape[1]

        # Load checkpoint first to recover architecture params saved during training
        # A trained fusion is required: without it the fusion would be random weights.
        if not fusion_checkpoint or not Path(fusion_checkpoint).exists():
            raise FileNotFoundError(
                f"Fusion checkpoint not found: {fusion_checkpoint}. "
                "Train the fusion first (deepsynth/fusion/train.py), or use use_cross_attention=False."
            )
        print(f"  Loading trained fusion from {fusion_checkpoint}")
        checkpoint = torch.load(fusion_checkpoint, map_location=device)

        # The fusion is rebuilt with exactly the sizes it was trained with, read from its checkpoint:
        # nothing is guessed or taken from a default. A checkpoint that does not record all of them
        # was made by an older fusion/train.py and must be trained again.
        needed = ("hidden_dim", "nhead", "d_tok", "dropout", "n_tok_cat", "n_tok_cont")
        missing = [k for k in needed if k not in checkpoint]
        if missing:
            raise ValueError(
                f"{fusion_checkpoint} does not record {missing}: it was made by an older "
                "deepsynth/fusion/train.py. Train the fusion again."
            )

        fusion = CrossAttentionFusion(
            d_cat=d_cat,
            d_cont=d_cont,
            hidden_dim=checkpoint["hidden_dim"],
            nhead=checkpoint["nhead"],
            d_tok=checkpoint["d_tok"],
            dropout=checkpoint["dropout"],
            n_tok_cat=checkpoint["n_tok_cat"],
            n_tok_cont=checkpoint["n_tok_cont"],
        ).to(device)

        fusion.load_state_dict(checkpoint["fusion_state_dict"])
        print(f"  Loaded checkpoint (trained for {checkpoint.get('epochs_trained', 'unknown')} epochs)")

        fusion.eval()
        with torch.no_grad():
            z_cat_enriched, z_cont_enriched = fusion(z_cat, z_cont)

        # Back to numpy for concatenation and saving
        latents_cat_enriched = z_cat_enriched.cpu().numpy()
        latents_cont_enriched = z_cont_enriched.cpu().numpy()

        print(f"  Applied fusion (hidden_dim={checkpoint['hidden_dim']})")
        print(f"  Cat enriched  : {latents_cat_enriched.shape}")
        print(f"  Cont enriched : {latents_cont_enriched.shape}")

        latents_joint = np.concatenate(
            [latents_cat_enriched, latents_cont_enriched], axis=1
        )
    else:
        # Simple concatenation along the feature dimension (use normalized latents)
        print("\n[5/5] Simple concatenation (without fusion)")
        latents_joint = np.concatenate([latents_cat_norm, latents_cont_norm], axis=1)

    # Step 6: save joint latents and metadata
    np.save(f"{out_dir}/latents_joint.npy", latents_joint)
    print(f"  Joint latents : {latents_joint.shape}")

    config = {
        "z_dim_cat": int(latents_cat_arr.shape[1]),
        "z_dim_cont": int(latents_cont_arr.shape[1]),
        "z_dim_joint": int(latents_joint.shape[1]),
        "vae_cat_checkpoint": vae_cat_checkpoint,
        "vae_cont_checkpoint": vae_cont_checkpoint,
        "cat_latents_file": cat_latents_file,
        "cont_latents_file": cont_latents_file,
        "use_cross_attention": use_cross_attention,
        "fusion_hidden_dim": checkpoint["hidden_dim"] if use_cross_attention else None,
        "fusion_dropout": checkpoint["dropout"] if use_cross_attention else None,
        "latent_normalization": {
            "cat_mean": cat_mean.tolist(),
            "cat_std": cat_std.tolist(),
            "cont_mean": cont_mean.tolist(),
            "cont_std": cont_std.tolist(),
        },
    }
    with open(f"{out_dir}/joint_config.json", "w") as f:
        json.dump(config, f, indent=2)

    print("ENCODING COMPLETE")
    print(f"\n Summary:")
    print(f"   - Cat/Ord  : {latents_cat_arr.shape}")
    print(f"   - Continue : {latents_cont_arr.shape}")
    print(f"   - Joint    : {latents_joint.shape}")
    print(f"\n Files created:")
    print(f"   - {out_dir}/latents_cat.npy")
    print(f"   - {out_dir}/latents_cont.npy")
    print(f"   - {out_dir}/latents_joint.npy")
    print(f"   - {out_dir}/joint_config.json")

    return latents_joint


# ---------------------------------------------------------------------------
# The three pipeline steps that build joint latents
# ---------------------------------------------------------------------------


def copy_latents(cfg: Config, experiment: Experiment) -> None:
    """Join both latent spaces without fusion, in joint_latents/ (the input of the fusion training).

    Args:
        cfg (Config): The run config (not used: every input is a file of the experiment).
        experiment (Experiment): The experiment folder (reads the trained VAEs, writes joint_latents/).
    """
    encode_joint_latents(**experiment.vaes(), out_dir=experiment.joint_dir,
                         use_cross_attention=False, fusion_checkpoint=None)


def encode_baseline(cfg: Config, experiment: Experiment) -> None:
    """Join both latent spaces without fusion, in joint_latents_nocross/ (the baseline).

    Args:
        cfg (Config): The run config (not used: every input is a file of the experiment).
        experiment (Experiment): The experiment folder (reads the trained VAEs, writes joint_latents_nocross/).
    """
    encode_joint_latents(**experiment.vaes(), out_dir=experiment.baseline_dir,
                         use_cross_attention=False, fusion_checkpoint=None)


def encode_with_fusion(cfg: Config, experiment: Experiment) -> None:
    """Join both latent spaces with the trained cross-attention fusion, in joint_latents/.

    Args:
        cfg (Config): The run config (not used: every input is a file of the experiment).
        experiment (Experiment): The experiment folder (reads the trained VAEs and the fusion, writes joint_latents/).
    """
    encode_joint_latents(**experiment.vaes(), out_dir=experiment.joint_dir,
                         use_cross_attention=True, fusion_checkpoint=experiment.fusion_checkpoint)


if __name__ == "__main__":
    run_from_command_line(copy_latents, encode_baseline, encode_with_fusion)
