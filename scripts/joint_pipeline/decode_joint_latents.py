"""scripts/joint_pipeline/decode_joint_latents.py

Split joint latent vectors produced by the diffusion model back into their
cat/ord and continuous components, decode each with its own pre-trained VAE,
then merge the results into a single synthetic CSV.

Pipeline:
    latents_joint.npy (from diffusion)
        → split on z_dim_cat boundary
        → (optional) denormalise with stats stored in joint_config.json
        → decode_latents_diffusion_cat.py  (subprocess)
        → decode_latents_diffusion_cont.py (subprocess)
        → pd.concat → synthetic_data_full.csv

Module structure:
    1. get_best_checkpoint()    – select the best VAE run from a metrics CSV
    2. decode_joint_latents()   – full split → decode → merge pipeline
    3. __main__                 – CLI entry point
"""

import argparse
import json
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts/diffusion")


# 1. Best-checkpoint selector


def get_best_checkpoint(metrics_csv, model_dir, checkpoint=None):
    """Select the best VAE checkpoint from a run-metrics CSV.

    Valid runs are those where the β controller converged within bounds.
    Among them, the run with the lowest composite score is chosen, and its
    checkpoint path is derived from `model_dir` (the same --output_dir /
    --model_dir used by run_training.py / decode_latents_VAE.py).

    If `checkpoint` is given explicitly, it overrides auto-selection: it is
    validated and returned as-is (useful for pinning a specific run).

    Args:
        metrics_csv (str): Path to the CSV produced by run_training.py.
                           Required columns: beta_ok (bool), score (float),
                           latents_file (str).
        model_dir (str):  Directory containing the checkpoint files
                           (e.g. "<EXP_DIR>/vae_cat/trained_model").
        checkpoint (str | None): Explicit checkpoint path to use instead of
                           auto-selecting the best run.

    Returns:
        str: Path to the selected .pth model checkpoint file.

    Raises:
        ValueError: If no valid runs exist, or if the run number cannot be
                    parsed from the latents filename.
        FileNotFoundError: If the resolved checkpoint path does not exist.
    """
    if checkpoint is not None:
        if not os.path.exists(checkpoint):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        print(f"✓ Using explicit checkpoint override: {checkpoint}")
        return checkpoint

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

    # The checkpoint lives in model_dir, named "vae_run{N}_vae.pth"
    checkpoint = os.path.join(model_dir, f"vae_run{run_num}_vae.pth")

    if not os.path.exists(checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    print(f"✓ Best run: {run_num} (score={best_run['score']:.4f})")
    print(f"  Checkpoint: {checkpoint}")

    return checkpoint


# 2. Full split → decode → merge pipeline


def decode_joint_latents(
    latents_joint_path="exp/diffusion/run/X_num_train.npy",
    joint_config_path="exp/joint_latents/joint_config.json",
    vae_cat_metrics="exp/vae_cat/AllSZ_run_metrics.csv",
    vae_cont_metrics="exp/vae_continue/AllSZ_run_metrics.csv",
    vae_cat_model_dir="exp/vae_cat/trained_model",
    vae_cont_model_dir="exp/vae_continue/trained_model",
    out_csv="exp/diffusion/synthetic_data_full.csv",
    processed_csv="data/BP_processed.csv",
    cat_checkpoint=None,
    cont_checkpoint=None,
    sample_cats=False,
    sample_ords=False,
    cat_temp=1.0,
    ord_temp=1.0,
    decoded_out_csv=None,
    metadata_json="data/BP_processed_metadata.json",
    quantile_transformers_pkl="data/BP_processed_quantile_transformers.pkl",
):
    """Decode joint diffusion latents back into a tabular synthetic dataset.

    The joint latent vector produced by the diffusion model concatenates the
    cat/ord VAE latents and the continuous VAE latents along the feature axis.
    This function reverses that process:

    Steps:
        1. Load joint_config.json to recover z_dim_cat and z_dim_cont.
        2. Select the best checkpoint for each VAE.
        3. Load the joint latent array (N, z_dim_cat + z_dim_cont).
        4. Split into cat/ord (N, z_dim_cat) and cont (N, z_dim_cont).
        5. Denormalise each block if normalisation stats are stored in the config.
        6. Decode each block by calling the respective decoding script in a
           subprocess (avoids import conflicts between the two VAE codebases).
        7. Concatenate the two decoded DataFrames column-wise and save.
        8. Clean up temporary files.

    Args:
        latents_joint_path (str) : Path to the joint .npy latents from diffusion
                                   (N, z_dim_joint).
        joint_config_path (str)  : Path to joint_config.json written by
                                   encode_joint_latents.py.
        vae_cat_metrics (str)    : Metrics CSV for the categorical/ordinal VAE.
        vae_cont_metrics (str)   : Metrics CSV for the continuous VAE.
        out_csv (str)            : Destination path for the merged synthetic CSV.
        processed_csv (str)      : Preprocessed data CSV (passed to the decoding
                                   sub-scripts for column metadata).
        decoded_out_csv (str)    : If set, also run scripts/preprocessing/decode_dataset.py
                                   on out_csv to recover human-readable values
                                   (original units/labels) at this path.
        metadata_json (str)      : Metadata JSON produced by build_dataset.py, passed
                                   through to decode_dataset.py.
        quantile_transformers_pkl (str): Fitted QuantileTransformers pickle produced
                                   by build_dataset.py, passed through to decode_dataset.py.

    Returns:
        pd.DataFrame: Merged synthetic dataset (N rows, all columns).

    Raises:
        subprocess.CalledProcessError: If either decoding subprocess fails.
    """

    print("JOINT LATENT DECODING")

    # Step 1: load the joint configuration
    print("\n[1/6] Loading configuration")
    with open(joint_config_path, "r") as f:
        config = json.load(f)

    z_dim_cat = config["z_dim_cat"]
    z_dim_cont = config["z_dim_cont"]
    print(f"  ✓ z_dim_cat  = {z_dim_cat}")
    print(f"  ✓ z_dim_cont = {z_dim_cont}")

    # Step 2: select the best checkpoint for each VAE
    print("\n[2/6] Selecting best checkpoints")
    vae_cat_checkpoint = get_best_checkpoint(vae_cat_metrics, vae_cat_model_dir, cat_checkpoint)
    vae_cont_checkpoint = get_best_checkpoint(vae_cont_metrics, vae_cont_model_dir, cont_checkpoint)

    print(f"\n[DEBUG] Selected checkpoints:")
    print(f"  VAE cat: {vae_cat_checkpoint}")
    print(f"  VAE cont: {vae_cont_checkpoint}")

    # Step 3: load the joint latent array
    print(f"\n[3/6] Loading joint latents")
    latents_joint = np.load(latents_joint_path)
    print(f"  ✓ Shape: {latents_joint.shape}")

    # Step 4: split into cat/ord and continuous blocks
    # The first z_dim_cat columns belong to the cat/ord VAE; the rest to cont.
    print("\n[4/6] Splitting latents")
    latents_cat = latents_joint[:, :z_dim_cat]
    latents_cont = latents_joint[:, z_dim_cat:]
    print(f"  ✓ Cat/Ord    : {latents_cat.shape}")
    print(f"  ✓ Continuous : {latents_cont.shape}")

    # Debug statistics help verify that the diffusion output is in the expected
    # normalised space before denormalisation is applied.
    print(f"\n  [DEBUG] Cat latent stats (post-diffusion, normalised space):")
    print(f"    - min: {latents_cat.min():.4f}, max: {latents_cat.max():.4f}")
    print(f"    - mean: {latents_cat.mean():.4f}, std: {latents_cat.std():.4f}")
    print(f"  [DEBUG] Continuous latent stats (post-diffusion, normalised space):")
    print(f"    - min: {latents_cont.min():.4f}, max: {latents_cont.max():.4f}")
    print(f"    - mean: {latents_cont.mean():.4f}, std: {latents_cont.std():.4f}")

    # Step 5: denormalise if stats were saved in the config
    # The diffusion model operates in a normalised latent space; we must undo
    # that normalisation before passing the vectors to the VAE decoders.
    norm = config.get("latent_normalization")
    if norm is not None:
        cat_mean = np.asarray(norm["cat_mean"], dtype=np.float32)
        cat_std = np.asarray(norm["cat_std"], dtype=np.float32)
        cont_mean = np.asarray(norm["cont_mean"], dtype=np.float32)
        cont_std = np.asarray(norm["cont_std"], dtype=np.float32)
        latents_cat = latents_cat * cat_std + cat_mean
        latents_cont = latents_cont * cont_std + cont_mean

        target_cat_std = float(cat_std.mean())
        target_cont_std = float(cont_std.mean())
        current_cat_std = float(latents_cat.std())
        current_cont_std = float(latents_cont.std())

        if current_cat_std > target_cat_std * 1.5:
            scale_cat = target_cat_std / current_cat_std
            latents_cat = cat_mean + (latents_cat - cat_mean) * scale_cat
            print(
                f"  ✓ Cat  : std after denorm = {current_cat_std:.4f} → "
                f"rescaled to {latents_cat.std():.4f} (target ≈ {target_cat_std:.4f})"
            )
        else:
            print(
                f"  ✓ Cat  : std after denorm = {current_cat_std:.4f} "
                f"(target ≈ {target_cat_std:.4f})"
            )

        if current_cont_std > target_cont_std * 1.5:
            scale_cont = target_cont_std / current_cont_std
            latents_cont = cont_mean + (latents_cont - cont_mean) * scale_cont
            print(
                f"  ✓ Cont : std after denorm = {current_cont_std:.4f} → "
                f"rescaled to {latents_cont.std():.4f} (target ≈ {target_cont_std:.4f})"
            )
        else:
            print(
                f"  ✓ Cont : std after denorm = {current_cont_std:.4f} "
                f"(target ≈ {target_cont_std:.4f})"
            )

        # Debug: compare after denorm with original latents
        print(f"\n[DEBUG] Cat latents APRÈS dénorm:")
        print(f"  mean={latents_cat.mean():.4f}, std={latents_cat.std():.4f}")
        print(f"  min={latents_cat.min():.4f}, max={latents_cat.max():.4f}")
    else:
        print(
            "\n[WARN] No 'latent_normalization' found in joint_config.json. "
            "Latents will be passed to the decoders as-is."
        )

    # Step 6: decode each block via dedicated subprocess scripts
    # Subprocesses are used to isolate the two VAE codebases, which may have
    # conflicting module-level state.
    temp_dir = os.path.dirname(out_csv)
    os.makedirs(temp_dir, exist_ok=True)

    temp_cat_latents = os.path.join(temp_dir, "temp_latents_cat.npy")
    temp_cont_latents = os.path.join(temp_dir, "temp_latents_cont.npy")
    temp_cat_csv = os.path.join(temp_dir, "temp_synth_cat.csv")
    temp_cont_csv = os.path.join(temp_dir, "temp_synth_cont.csv")

    # Persist the split latents to disk so the subprocesses can read them
    np.save(temp_cat_latents, latents_cat)
    np.save(temp_cont_latents, latents_cont)

    # Decode the cat/ord block
    print("\n[5/6] Decoding cat/ord latents")
    cmd_cat = [
        "python",
        "scripts/diffusion/decode_latents_diffusion_cat.py",
        "--checkpoint",
        vae_cat_checkpoint,
        "--latents",
        temp_cat_latents,
        "--processed",
        processed_csv,
        "--output",
        temp_cat_csv,
        "--train_config",
        f"{vae_cat_model_dir}/train_config.json",
        "--cat_temp", str(cat_temp),
        "--ord_temp", str(ord_temp),
    ]
    if sample_cats:
        cmd_cat.append("--sample_cats")
    if sample_ords:
        cmd_cat.append("--sample_ords")
    subprocess.run(
        cmd_cat,
        check=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join([".", "scripts/vae_cat"])},
    )

    # Decode the continuous block
    print("\n[6/6] Decoding continuous latents...")
    cmd_cont = [
        "python",
        "scripts/diffusion/decode_latents_diffusion_cont.py",
        "--latents",
        temp_cont_latents,
        "--checkpoint",
        vae_cont_checkpoint,
        "--processed_csv",
        processed_csv,
        "--out_csv",
        temp_cont_csv,
        "--cat_temp", str(cat_temp),
        "--ord_temp", str(ord_temp),
    ]
    if sample_cats:
        cmd_cont.append("--sample_cats")
    if sample_ords:
        cmd_cont.append("--sample_ords")
    subprocess.run(
        cmd_cont,
        check=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join([".", "scripts/vae_continue"])},
    )

    # Step 7: merge the two decoded DataFrames column-wise
    print("\n[7/7] Merging decoded data")
    df_cat = pd.read_csv(temp_cat_csv)
    # decode_latents_diffusion_cat.py prepends a metadata/type row (unlike
    # decode_latents_diffusion_cont.py, which doesn't) — drop it here so both
    # blocks have the same row count and align sample-for-sample.
    df_cat = df_cat.iloc[1:].reset_index(drop=True)
    df_cont = pd.read_csv(temp_cont_csv)
    df_full = pd.concat([df_cat, df_cont], axis=1)

    # Save the final merged dataset
    df_full.to_csv(out_csv, index=False)

    # Step 8: remove temporary files (keep CSV files for analysis)
    for f in [temp_cat_latents, temp_cont_latents]:
        if os.path.exists(f):
            os.remove(f)
    print(f"\n Kept temporary CSV files for analysis:")
    print(f"   - {temp_cat_csv}")
    print(f"   - {temp_cont_csv}")

    print("DECODING COMPLETE")
    print(f"\n Summary:")
    print(f"   - Cat/Ord latents  : {latents_cat.shape}")
    print(f"   - Continuous latents: {latents_cont.shape}")
    print(f"   - Final dataset    : {df_full.shape}")
    print(f"\n Output file:")
    print(f"   - {out_csv}")

    # Step 9 (optional): recover human-readable values via decode_dataset.py.
    # out_csv above keeps the encoded layout (integer cat/ord codes,
    # quantile-normalized continuous floats) — decode_dataset.py inverts that
    # back to the original units/labels using the metadata + fitted
    # QuantileTransformers saved by build_dataset.py.
    if decoded_out_csv:
        print(f"\n[8/8] Decoding to human-readable values")
        cmd_decode = [
            "python",
            "scripts/preprocessing/decode_dataset.py",
            "--input", out_csv,
            "--output", decoded_out_csv,
            "--metadata", metadata_json,
            "--quantile-transformers", quantile_transformers_pkl,
        ]
        subprocess.run(cmd_decode, check=True, env={**os.environ, "PYTHONPATH": "."})
        print(f"   - {decoded_out_csv}")

    return df_full


# 3. CLI entry point

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Decode joint latents into separate cat/ord and continuous data"
    )
    parser.add_argument(
        "--latents_joint_path",
        default="exp/diffusion/run/X_num_train.npy",
        help="Path to joint latents produced by the diffusion model (.npy)",
    )
    parser.add_argument(
        "--joint_config_path",
        default="exp/joint_latents/joint_config.json",
        help="Path to joint_config.json (written by encode_joint_latents.py)",
    )
    parser.add_argument(
        "--vae_cat_metrics",
        default="exp/vae_cat/AllSZ_run_metrics.csv",
        help="Path to the cat/ord VAE run-metrics CSV",
    )
    parser.add_argument(
        "--vae_cont_metrics",
        default="exp/vae_continue/AllSZ_run_metrics.csv",
        help="Path to the continuous VAE run-metrics CSV",
    )
    parser.add_argument(
        "--out_csv",
        default="exp/diffusion/synthetic_data_full.csv",
        help="Output path for the merged synthetic dataset",
    )
    parser.add_argument(
        "--processed_csv",
        default="data/BP_processed.csv",
        help="Path to the preprocessed data CSV (used for column metadata)",
    )
    parser.add_argument(
        "--sample_cats", action="store_true", default=False,
        help="Sample categoricals stochastically (softmax) instead of argmax",
    )
    parser.add_argument(
        "--sample_ords", action="store_true", default=False,
        help="Sample ordinals stochastically (softmax) instead of expected-value",
    )
    parser.add_argument(
        "--cat_temp", type=float, default=1.0,
        help="Temperature for categorical softmax sampling (>1 = flatter distribution)",
    )
    parser.add_argument(
        "--ord_temp", type=float, default=1.0,
        help="Temperature for ordinal softmax (>1 = flatter distribution)",
    )
    parser.add_argument(
        "--decoded_out_csv", default=None,
        help="If set, also decode out_csv into human-readable values (original "
             "units/labels) at this path via scripts/preprocessing/decode_dataset.py",
    )
    parser.add_argument(
        "--metadata_json",
        default="data/BP_processed_metadata.json",
        help="Metadata JSON produced by build_dataset.py (for --decoded_out_csv)",
    )
    parser.add_argument(
        "--quantile_transformers_pkl",
        default="data/BP_processed_quantile_transformers.pkl",
        help="Fitted QuantileTransformers pickle produced by build_dataset.py "
             "(for --decoded_out_csv)",
    )
    parser.add_argument(
        "--cat_model_dir",
        default="exp/vae_cat/trained_model",
        help="Directory containing cat/ord VAE checkpoints (run_training.py's --output_dir)",
    )
    parser.add_argument(
        "--cont_model_dir",
        default="exp/vae_continue/trained_model",
        help="Directory containing continuous VAE checkpoints (run_training.py's --output_dir)",
    )
    parser.add_argument(
        "--checkpoint_cat",
        default=None,
        help="Explicit cat/ord VAE checkpoint (.pth), overrides auto-selection",
    )
    parser.add_argument(
        "--checkpoint_cont",
        default=None,
        help="Explicit continuous VAE checkpoint (.pth), overrides auto-selection",
    )
    args = parser.parse_args()

    decode_joint_latents(
        latents_joint_path=args.latents_joint_path,
        joint_config_path=args.joint_config_path,
        vae_cat_metrics=args.vae_cat_metrics,
        vae_cont_metrics=args.vae_cont_metrics,
        vae_cat_model_dir=args.cat_model_dir,
        vae_cont_model_dir=args.cont_model_dir,
        out_csv=args.out_csv,
        processed_csv=args.processed_csv,
        cat_checkpoint=args.checkpoint_cat,
        cont_checkpoint=args.checkpoint_cont,
        sample_cats=args.sample_cats,
        sample_ords=args.sample_ords,
        cat_temp=args.cat_temp,
        ord_temp=args.ord_temp,
        decoded_out_csv=args.decoded_out_csv,
        metadata_json=args.metadata_json,
        quantile_transformers_pkl=args.quantile_transformers_pkl,
    )
