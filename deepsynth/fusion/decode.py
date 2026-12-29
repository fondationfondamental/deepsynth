"""deepsynth/fusion/decode.py

Split joint latent vectors produced by the diffusion model back into their
cat/ord and continuous components, decode each with its own pre-trained VAE,
then merge the results into a single synthetic CSV.

Pipeline:
    latents_joint.npy (from diffusion)
        → split on z_dim_cat boundary
        → (optional) denormalise with stats stored in joint_config.json
        → decode_categorical_latents()  (deepsynth/vae_cat/decode.py, in a fresh process)
        → decode_continuous_latents()   (deepsynth/vae_continue/decode.py, in a fresh process)
        → pd.concat → synthetic_data_full.csv

Each decoder runs in its own fresh process, as it always did: both reseed the global
random generators, and the diffusion search (which runs with one torch thread) calls
this function once per candidate. See deepsynth/utils/process.py.

Module structure:
    1. decode_joint_latents()   – full split → decode → merge pipeline (the step)
    2. check_baseline(), check_fusion(), decode_synthetic() – the three steps; run alone: python -m deepsynth.fusion.decode <step> --config <config> --experiment <experiment folder>
(The run selection is deepsynth/utils/vae_runs.py.)
"""

import json
import os
import re

import numpy as np
import pandas as pd

from deepsynth.preprocessing.decode_dataset import decode_dataset
from deepsynth.utils.process import run_in_fresh_process
from deepsynth.utils.vae_runs import checkpoint_of, select_best_run
from deepsynth.config import Config
from deepsynth.experiment import Experiment, run_from_command_line
from deepsynth.vae_cat.decode import decode_categorical_latents
from deepsynth.vae_continue.decode import decode_continuous_latents


# Full split → decode → merge pipeline


def shrink_block(latents: np.ndarray, mean: np.ndarray, std: np.ndarray, ratio: float | None,
                 name: str) -> np.ndarray:
    """The rule decoding.block_std_max_ratio on one denormalised latent block (cat or cont), with its log line.

    If the global std of the block is above ratio x the mean of its per-dimension training stds, the block is
    shrunk around the per-dimension training means back to that mean std. Like decoding.cont_std_max, the
    global std also counts the differences between the dimensions' means. The ratio (1.5 in the configs that
    reproduce earlier runs) has no recorded justification; null turns the rule off.

    Args:
        latents (np.ndarray): The denormalised block, shape (N, z_dim).
        mean (np.ndarray): Its per-dimension training means (latent_normalization in joint_config.json).
        std (np.ndarray): Its per-dimension training stds.
        ratio (float | None): decoding.block_std_max_ratio; None = never shrink.
        name (str): "Cat " or "Cont", for the log.

    Returns:
        np.ndarray: The block, unchanged if the rule did not fire.
    """
    target_std = float(std.mean())
    current_std = float(latents.std())
    spreads = (f"std after denorm = {current_std:.4f}, mean per-dimension std "
               f"{float(latents.std(axis=0).mean()):.4f} (target ≈ {target_std:.4f})")
    if ratio is None:
        print(f"  ✓ {name} : {spreads}; block rescaling off (decoding.block_std_max_ratio: null)")
        return latents
    if not current_std > target_std * ratio:
        print(f"  ✓ {name} : {spreads}; block rescaling did not fire (limit {ratio:g} x target)")
        return latents
    shrunk = mean + (latents - mean) * (target_std / current_std)
    print(f"  ✓ {name} : {spreads}; block rescaling fired → std {shrunk.std():.4f} (limit {ratio:g} x target)")
    return shrunk


def decode_joint_latents(
    *,
    latents_joint_path: str,
    joint_config_path: str,
    vae_cat_metrics: str,
    vae_cont_metrics: str,
    vae_cat_model_dir: str,
    vae_cont_model_dir: str,
    out_csv: str,
    processed_csv: str,
    seed: int,
    sample_cats: bool,
    sample_ords: bool,
    cat_temp: float,
    ord_temp: float,
    cont_std_max: float | None,
    block_std_max_ratio: float | None,
    decoded_out_csv: str | None = None,
    derived_totals_csv: str | None = None,
    metadata_json: str | None = None,
    quantile_transformers_pkl: str | None = None,
) -> pd.DataFrame:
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
        6. Decode each block with its VAE's decoder, each in a fresh process
           (see the module docstring).
        7. Concatenate the two decoded DataFrames column-wise and save.
        8. Clean up temporary files.

    Args:
        latents_joint_path (str) : Path to the joint .npy latents from diffusion
                                   (N, z_dim_joint).
        joint_config_path (str)  : Path to joint_config.json written by
                                   the encoding step (fusion/encode.py).
        vae_cat_metrics (str)    : Metrics CSV for the categorical/ordinal VAE.
        vae_cont_metrics (str)   : Metrics CSV for the continuous VAE.
        out_csv (str)            : Destination path for the merged synthetic CSV.
        processed_csv (str)      : Preprocessed data CSV (passed to the decoding
                                   sub-scripts for column metadata).
        seed (int)               : Random seed given to both decoders.
        sample_cats (bool)       : Draw categories from the softmax (False: most probable class).
        sample_ords (bool)       : Draw ordinal levels from the softmax (cat/ord decoder only;
                                   the continuous decoder always samples them).
        cat_temp (float)         : Softmax temperature of the categorical heads.
        ord_temp (float)         : Softmax temperature of the ordinal heads.
        cont_std_max (float | None): decoding.cont_std_max, given to the continuous decoder
                                   (see vae_continue/decode.py, shrink_latents; None = off).
        block_std_max_ratio (float | None): decoding.block_std_max_ratio, applied after denormalisation
                                   (see shrink_block; None = off).
        decoded_out_csv (str)    : If set, also run decode_dataset (deepsynth/preprocessing/decode_dataset.py)
                                   on out_csv to recover human-readable values
                                   (original units/labels) at this path.
        derived_totals_csv (str | None): With decoded_out_csv and decoding.derived_columns (TEMPORARY), the CSV
                                   where decode_dataset writes the totals and their items as numbers.
        metadata_json (str): Metadata JSON produced by build_dataset.py, passed
                                   through to decode_dataset.py.
        quantile_transformers_pkl (str): Fitted QuantileTransformers pickle produced
                                   by build_dataset.py, passed through to decode_dataset.py.

    Returns:
        pd.DataFrame: Merged synthetic dataset (N rows, all columns).

    Raises:
        deepsynth.utils.process.ProcessFailed: If a decoder fails.
        ValueError: If decoded_out_csv is given without metadata_json and quantile_transformers_pkl.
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
    cat_run, _ = select_best_run(vae_cat_metrics)
    vae_cat_checkpoint = checkpoint_of(cat_run, vae_cat_model_dir)
    cont_run, _ = select_best_run(vae_cont_metrics)
    vae_cont_checkpoint = checkpoint_of(cont_run, vae_cont_model_dir)
    print(f"  VAE cat/ord run: {cat_run}, continuous run: {cont_run}")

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

        latents_cat = shrink_block(latents_cat, cat_mean, cat_std, block_std_max_ratio, "Cat ")
        latents_cont = shrink_block(latents_cont, cont_mean, cont_std, block_std_max_ratio, "Cont")

        # Debug: compare after denorm with original latents
        print(f"\n[DEBUG] Cat latents AFTER denorm:")
        print(f"  mean={latents_cat.mean():.4f}, std={latents_cat.std():.4f}")
        print(f"  min={latents_cat.min():.4f}, max={latents_cat.max():.4f}")
    else:
        print(
            "\n[WARN] No 'latent_normalization' found in joint_config.json. "
            "Latents will be passed to the decoders as-is."
        )

    # Step 6: decode each block, each decoder in a fresh process (see the module docstring)
    temp_dir = os.path.dirname(out_csv)
    os.makedirs(temp_dir, exist_ok=True)

    temp_cat_latents = os.path.join(temp_dir, "temp_latents_cat.npy")
    temp_cont_latents = os.path.join(temp_dir, "temp_latents_cont.npy")
    temp_cat_csv = os.path.join(temp_dir, "temp_synth_cat.csv")
    temp_cont_csv = os.path.join(temp_dir, "temp_synth_cont.csv")

    # Persist the split latents to disk so the decoders can read them
    np.save(temp_cat_latents, latents_cat)
    np.save(temp_cont_latents, latents_cont)

    # Decode the cat/ord block
    print("\n[5/6] Decoding cat/ord latents")
    run_in_fresh_process(
        decode_categorical_latents,
        checkpoint=vae_cat_checkpoint,
        latents=temp_cat_latents,
        processed=processed_csv,
        output=temp_cat_csv,
        train_config=f"{vae_cat_model_dir}/train_config.json",
        sample_cats=sample_cats,
        sample_ords=sample_ords,
        cat_temp=cat_temp,
        ord_temp=ord_temp,
        seed=seed,
    )

    # Decode the continuous block
    print("\n[6/6] Decoding continuous latents...")
    run_in_fresh_process(
        decode_continuous_latents,
        latents=temp_cont_latents,
        checkpoint=vae_cont_checkpoint,
        processed_csv=processed_csv,
        out_csv=temp_cont_csv,
        sample_cats=sample_cats,
        cat_temp=cat_temp,
        ord_temp=ord_temp,
        seed=seed,
        cont_std_max=cont_std_max,
    )

    # Step 7: merge the two decoded DataFrames column-wise
    print("\n[7/7] Merging decoded data")
    df_cat = pd.read_csv(temp_cat_csv)
    # deepsynth/vae_cat/decode.py prepends a metadata/type row (unlike
    # deepsynth/vae_continue/decode.py, which doesn't) — drop it here so both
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
        if not metadata_json or not quantile_transformers_pkl:
            raise ValueError("decoded_out_csv needs metadata_json and quantile_transformers_pkl")
        print(f"\n[8/8] Decoding to human-readable values")
        run_in_fresh_process(
            decode_dataset,
            input_csv=out_csv,
            output_csv=decoded_out_csv,
            metadata_json=metadata_json,
            quantile_transformers_pkl=quantile_transformers_pkl,
            derived_totals_csv=derived_totals_csv,
        )
        print(f"   - {decoded_out_csv}")

    return df_full


# ---------------------------------------------------------------------------
# The three pipeline steps that decode joint latents
# ---------------------------------------------------------------------------


def check_picking(cfg: Config) -> dict[str, bool | float]:
    """How the two joint checks pick the categorical and ordinal values.

    decoding.checks_draw false: without sampling (most probable class, rounded expected ordinal level),
    temperature 1. True: with the decoding settings of the config, exactly as decode_synthetic, so the
    stage scores of the checks and of the final table use the same rule (SCIENCE_NOTES.md §25).

    Args:
        cfg (Config): The run config (decoding).

    Returns:
        dict[str, bool | float]: sample_cats, sample_ords, cat_temp, ord_temp for decode_joint_latents.
    """
    dec = cfg.decoding
    if dec.checks_draw:
        return dict(sample_cats=dec.sample_cats, sample_ords=dec.sample_ords, cat_temp=dec.cat_temp,
                    ord_temp=dec.ord_temp)
    return dict(sample_cats=False, sample_ords=False, cat_temp=1.0, ord_temp=1.0)


def shrink_rules(cfg: Config) -> dict[str, float | None]:
    """The two latent-shrinking rules of the config, for decode_joint_latents.

    Args:
        cfg (Config): The run config (decoding).

    Returns:
        dict[str, float | None]: cont_std_max and block_std_max_ratio (None = rule off).
    """
    return dict(cont_std_max=cfg.decoding.cont_std_max, block_std_max_ratio=cfg.decoding.block_std_max_ratio)


def check_baseline(cfg: Config, experiment: Experiment) -> None:
    """Check the baseline without fusion: decode its joint latents back to a table.

    The categorical and ordinal values are picked as check_picking says (decoding.checks_draw).

    Args:
        cfg (Config): The run config (decoding).
        experiment (Experiment): The experiment folder (reads joint_latents_nocross/, writes its reconstruction).
    """
    decode_joint_latents(
        latents_joint_path=experiment.baseline_latents, joint_config_path=experiment.baseline_config,
        **experiment.vaes(), out_csv=experiment.baseline_reconstructed, processed_csv=experiment.dataset_csv,
        quantile_transformers_pkl=experiment.quantile_transformers, seed=cfg.decoding.seed,
        **check_picking(cfg), **shrink_rules(cfg))


def check_fusion(cfg: Config, experiment: Experiment) -> None:
    """Check the joint latents with fusion: decode them back to a table.

    The categorical and ordinal values are picked as check_picking says (decoding.checks_draw).

    Args:
        cfg (Config): The run config (decoding).
        experiment (Experiment): The experiment folder (reads joint_latents/, writes its reconstruction).
    """
    decode_joint_latents(
        latents_joint_path=experiment.joint_latents, joint_config_path=experiment.joint_config,
        **experiment.vaes(), out_csv=experiment.joint_reconstructed, processed_csv=experiment.dataset_csv,
        seed=cfg.decoding.seed, **check_picking(cfg), **shrink_rules(cfg))


def decode_synthetic(cfg: Config, experiment: Experiment) -> None:
    """Decode the latents generated by the diffusion model into the synthetic table.

    Writes the synthetic table in the encoded layout (synthetic_data_full.csv) and in the original
    units and labels (synthetic_data_decoded.csv). With decoding.derived_columns (TEMPORARY), the totals are computed
    from the decoded items and also written, with their items, in derived_totals_synthetic.csv.

    Args:
        cfg (Config): The run config (decoding).
        experiment (Experiment): The experiment folder (reads the generated latents and the trained VAEs).
    """
    dec = cfg.decoding
    decode_joint_latents(
        processed_csv=experiment.dataset_csv, latents_joint_path=experiment.generated_latents,
        joint_config_path=experiment.joint_config, **experiment.vaes(), out_csv=experiment.synthetic_csv,
        sample_cats=dec.sample_cats, sample_ords=dec.sample_ords, cat_temp=dec.cat_temp, ord_temp=dec.ord_temp,
        decoded_out_csv=experiment.synthetic_decoded_csv, quantile_transformers_pkl=experiment.quantile_transformers,
        metadata_json=experiment.metadata_json, derived_totals_csv=experiment.derived_totals_synthetic_csv,
        seed=dec.seed, **shrink_rules(cfg))


if __name__ == "__main__":
    run_from_command_line(check_baseline, check_fusion, decode_synthetic)
