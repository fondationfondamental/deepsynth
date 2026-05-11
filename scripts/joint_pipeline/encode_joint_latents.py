"""scripts/joint_pipeline/encode_joint_latents.py

Encode categorical/ordinal and continuous data separately with their own
pre-trained VAEs, then concatenate the latent vectors into a single joint
representation for downstream diffusion model training.

Pipeline:
    metrics CSVs (cat + cont)
        → get_best_checkpoint()       – select the best run per VAE
        → copy latents_{cat,cont}.npy
        → (optional) CrossAttentionFusion
        → np.concatenate
        → latents_joint.npy + joint_config.json

Module structure:
    1. get_best_checkpoint()    – pick the best VAE run from a metrics CSV
    2. encode_joint_latents()   – full encoding + fusion pipeline
    3. __main__                 – CLI entry point
"""

import argparse
import json
import os
import re
import shutil
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "scripts/vae_cat")
sys.path.insert(0, "scripts/vae_continue")
sys.path.insert(0, "scripts/joint_pipeline")

from cross_attention import CrossAttentionFusion


# 1. Best-checkpoint selector


def get_best_checkpoint(metrics_csv):
    """Select the best VAE checkpoint from a run-metrics CSV.

    Valid runs are those where the β controller converged within bound.
    Among them, the run with the lowest composite score is chosen.  The
    corresponding checkpoint path is reconstructed from the run number
    embedded in the latents filename.

    Args:
        metrics_csv (str): Path to the CSV produced by run_training.py.
                           Required columns: beta_ok (bool), score (float),
                           latents_file (str).

    Returns:
        tuple[str, str]:
            checkpoint    : Absolute path to the best .pth model file.
            latents_file  : Path to the matching .npy latents array.

    Raises:
        ValueError: If no valid runs exist, or if the run number cannot be
                    parsed from the latents filename.
        FileNotFoundError: If the reconstructed checkpoint path does not exist.
    """
    df = pd.read_csv(metrics_csv)

    # Keep only runs where β stayed within the acceptable range
    valid_runs = df[df["beta_ok"] == True]
    if len(valid_runs) == 0:
        raise ValueError(f"No valid runs found in {metrics_csv}")

    # Lower score is better (composite metric from evaluate_model)
    best_run = valid_runs.loc[valid_runs["score"].idxmin()]
    latents_file = best_run["latents_file"]

    # Extract the run index from a filename like "…_run3.npy"
    match = re.search(r"run(\d+)", latents_file)
    if not match:
        raise ValueError(f"Cannot extract run number from {latents_file}")

    run_num = match.group(1)
    # The checkpoint lives next to the metrics CSV, named "vae_run{N}_vae.pth"
    base_dir = os.path.dirname(metrics_csv)
    checkpoint = os.path.join(base_dir, f"vae_run{run_num}_vae.pth")

    if not os.path.exists(checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    print(f"✓ Best run: {run_num} (score={best_run['score']:.4f})")
    print(f"  Checkpoint: {checkpoint}")
    print(f"  Latents: {latents_file}")

    return checkpoint, latents_file


# 2. Full encoding and fusion pipeline


def encode_joint_latents(
    data_csv="data/AllSZ_processed_test2.csv",
    vae_cat_metrics="exp/vae_cat/AllSZ_run_metrics.csv",
    vae_cont_metrics="exp/vae_continue/AllSZ_run_metrics.csv",
    out_dir="exp/joint_latents",
    use_cross_attention=False,
    nhead=8,
    dropout=0.1,
):
    """Combine cat/ord and continuous VAE latents into a joint representation.

    The function reuses the .npy latent files already produced by each VAE's
    training run.  The two arrays are then either concatenated directly or
    first passed through a CrossAttentionFusion module so each modality can
    attend to the other before being joined.

    Steps:
        1. Select the best checkpoint for each VAE via get_best_checkpoint().
        2. Copy the corresponding latent arrays into out_dir.
        3. Load both arrays and verify they have the same number of samples.
        4. Optionally apply CrossAttentionFusion (cat ↔ cont cross-attention).
        5. Concatenate and save the joint latents + a config JSON.

    Args:
        data_csv (str)            : Path to the preprocessed CSV (reserved for
                                    future use; latents are copied, not recomputed).
        vae_cat_metrics (str)     : Metrics CSV for the categorical/ordinal VAE.
        vae_cont_metrics (str)    : Metrics CSV for the continuous VAE.
        out_dir (str)             : Directory where all output files are written.
        use_cross_attention (bool): If True, run CrossAttentionFusion before
                                    concatenation so each latent space attends
                                    to the other.
        nhead (int)               : Number of attention heads (only used when
                                    use_cross_attention is True).
        dropout (float)           : Dropout rate for the attention module (only
                                    used when use_cross_attention is True).

    Returns:
        np.ndarray: Joint latent array of shape (N, z_dim_cat + z_dim_cont).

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
    vae_cat_checkpoint, cat_latents_file = get_best_checkpoint(vae_cat_metrics)
    vae_cont_checkpoint, cont_latents_file = get_best_checkpoint(vae_cont_metrics)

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

    # Step 4: with or without cross-attention
    if use_cross_attention:
        # CrossAttentionFusion lets each modality attend to the other before
        # concatenation, enriching each latent with cross-modal context.
        print("\n[5/5] Application de la cross-attention")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Convert to tensors
        z_cat = torch.from_numpy(latents_cat_arr).float().to(device)
        z_cont = torch.from_numpy(latents_cont_arr).float().to(device)

        # Instantiate the fusion module with the correct input dimensions
        d_cat = z_cat.shape[1]
        d_cont = z_cont.shape[1]
        cross_attn = CrossAttentionFusion(
            d_cat=d_cat, d_cont=d_cont, nhead=nhead, dropout=dropout
        ).to(device)
        cross_attn.eval()
        with torch.no_grad():
            z_cat_enriched, z_cont_enriched = cross_attn(z_cat, z_cont)

        # Back to numpy for concatenation and saving
        latents_cat_enriched = z_cat_enriched.cpu().numpy()
        latents_cont_enriched = z_cont_enriched.cpu().numpy()

        print(f"  Applied cross-attention (nhead={nhead})")
        print(f"  Cat enriched  : {latents_cat_enriched.shape}")
        print(f"  Cont enriched : {latents_cont_enriched.shape}")

        latents_joint = np.concatenate(
            [latents_cat_enriched, latents_cont_enriched], axis=1
        )
    else:
        # Simple concatenation along the feature dimension
        print("\n[5/5] Simple concatenation (without cross-attention)")
        latents_joint = np.concatenate([latents_cat_arr, latents_cont_arr], axis=1)

    # Step 5: save joint latents and metadata
    np.save(f"{out_dir}/latents_joint.npy", latents_joint)
    print(f"  Joint latents : {latents_joint.shape}")

    config = {
        "z_dim_cat": int(latents_cat_arr.shape[1]),
        "z_dim_cont": int(latents_cont_arr.shape[1]),
        "z_dim_joint": int(latents_joint.shape[1]),
        "n_samples": int(latents_joint.shape[0]),
        "vae_cat_checkpoint": vae_cat_checkpoint,
        "vae_cont_checkpoint": vae_cont_checkpoint,
        "use_cross_attention": use_cross_attention,
        "cross_attention_nhead": nhead if use_cross_attention else None,
        "cross_attention_dropout": dropout if use_cross_attention else None,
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


# 3. CLI entry point

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Encode and join cat/ord and continuous latents"
    )
    parser.add_argument(
        "--data_csv",
        default="data/AllSZ_processed_test2.csv",
        help="Path to preprocessed data CSV",
    )
    parser.add_argument(
        "--vae_cat_metrics",
        default="exp/vae_cat/AllSZ_run_metrics.csv",
        help="Path to VAE cat/ord metrics CSV",
    )
    parser.add_argument(
        "--vae_cont_metrics",
        default="exp/vae_continue/AllSZ_run_metrics.csv",
        help="Path to VAE continue metrics CSV",
    )
    parser.add_argument(
        "--out_dir",
        default="exp/joint_latents",
        help="Output directory for joint latents",
    )
    parser.add_argument(
        "--use_cross_attention",
        action="store_true",
        default=False,
        help="Apply cross-attention before concatenation (default: False)",
    )
    parser.add_argument(
        "--no_cross_attention",
        action="store_true",
        help="Disable cross-attention (simple concatenation)",
    )
    parser.add_argument(
        "--nhead",
        type=int,
        default=16,
        help="Number of attention heads for cross-attention (default: 16)",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.1,
        help="Dropout rate for cross-attention (default: 0.1)",
    )
    args = parser.parse_args()

    # --no_cross_attention takes priority over --use_cross_attention
    if args.no_cross_attention:
        args.use_cross_attention = False

    encode_joint_latents(
        data_csv=args.data_csv,
        vae_cat_metrics=args.vae_cat_metrics,
        vae_cont_metrics=args.vae_cont_metrics,
        out_dir=args.out_dir,
        use_cross_attention=args.use_cross_attention,
        nhead=args.nhead,
        dropout=args.dropout,
    )
