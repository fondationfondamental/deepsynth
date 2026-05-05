"""
Sépare les latents joints puis décode cat/ord et continue séparément.
"""

import argparse
import numpy as np
import pandas as pd
import json
import sys
import os
import re

sys.path.insert(0, "scripts/diffusion")


def get_best_checkpoint(metrics_csv):
    df = pd.read_csv(metrics_csv)
    valid_runs = df[df["beta_ok"] == True]
    if len(valid_runs) == 0:
        raise ValueError(f"No valid runs found in {metrics_csv}")
    best_run = valid_runs.loc[valid_runs["score"].idxmin()]
    latents_file = best_run["latents_file"]
    match = re.search(r"run(\d+)", latents_file)
    if not match:
        raise ValueError(f"Cannot extract run number from {latents_file}")

    run_num = match.group(1)

    base_dir = os.path.dirname(metrics_csv)
    checkpoint = os.path.join(base_dir, f"vae_run{run_num}_vae.pth")

    if not os.path.exists(checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    print(f"✓ Best run: {run_num} (score={best_run['score']:.4f})")
    print(f"  Checkpoint: {checkpoint}")

    return checkpoint


def decode_joint_latents(
    latents_joint_path="exp/diffusion/run/X_num_train.npy",
    joint_config_path="exp/joint_latents/joint_config.json",
    vae_cat_metrics="exp/vae_cat/AllSZ_run_metrics.csv",
    vae_cont_metrics="exp/vae_continue/AllSZ_run_metrics.csv",
    out_csv="exp/diffusion/synthetic_data_full.csv",
    processed_csv="data/AllSZ_processed_test2.csv",
):
    """
    Décode les latents joints en séparant cat/ord et continue.

    Args:
        latents_joint_path : latents générés par diffusion (N, z_dim_joint)
        joint_config_path  : config avec z_dim_cat et z_dim_cont
        vae_cat_metrics    : CSV avec les métriques des runs VAE cat/ord
        vae_cont_metrics   : CSV avec les métriques des runs VAE continue
        out_csv            : fichier de sortie pour les données synthétiques
        processed_csv      : données preprocessed

    Outputs:
        - synthetic_data_full.csv : données synthétiques complètes
    """

    print("\n" + "=" * 70)
    print("DÉCODAGE DES LATENTS JOINTS")
    print("=" * 70)

    # 1. Charger config
    print("\n[1/6] Chargement de la configuration...")
    with open(joint_config_path, "r") as f:
        config = json.load(f)

    z_dim_cat = config["z_dim_cat"]
    z_dim_cont = config["z_dim_cont"]
    print(f"  ✓ z_dim_cat  = {z_dim_cat}")
    print(f"  ✓ z_dim_cont = {z_dim_cont}")

    # 2. Trouver les meilleurs checkpoints
    print("\n[2/6] Sélection des meilleurs checkpoints...")
    vae_cat_checkpoint = get_best_checkpoint(vae_cat_metrics)
    vae_cont_checkpoint = get_best_checkpoint(vae_cont_metrics)

    # 3. Charger latents joints
    print(f"\n[3/6] Chargement des latents joints...")
    latents_joint = np.load(latents_joint_path)
    print(f"  ✓ Shape: {latents_joint.shape}")

    # 4. Séparer
    print("\n[4/6] Séparation des latents...")
    latents_cat = latents_joint[:, :z_dim_cat]
    latents_cont = latents_joint[:, z_dim_cat:]
    print(f"  ✓ Cat/Ord  : {latents_cat.shape}")
    print(f"  ✓ Continue : {latents_cont.shape}")

    # 5. Décoder cat/ord
    print("\n[5/6] Décodage cat/ord...")
    # Importer les fonctions de décodage
    from decode_latents_diffusion_cat import main as decode_cat_main
    from decode_latents_diffusion_cont import main as decode_cont_main

    # Sauvegarder temporairement les latents séparés
    temp_dir = os.path.dirname(out_csv)
    os.makedirs(temp_dir, exist_ok=True)

    temp_cat_latents = os.path.join(temp_dir, "temp_latents_cat.npy")
    temp_cont_latents = os.path.join(temp_dir, "temp_latents_cont.npy")
    temp_cat_csv = os.path.join(temp_dir, "temp_synth_cat.csv")
    temp_cont_csv = os.path.join(temp_dir, "temp_synth_cont.csv")

    np.save(temp_cat_latents, latents_cat)
    np.save(temp_cont_latents, latents_cont)

    # Décoder via les scripts existants
    import subprocess

    # Décoder cat/ord
    cmd_cat = [
        "python",
        "scripts/diffusion/decode_latents_diffusion_cat.py",
        "--latents",
        temp_cat_latents,
        "--checkpoint",
        vae_cat_checkpoint,
        "--processed_csv",
        processed_csv,
        "--out_csv",
        temp_cat_csv,
    ]
    subprocess.run(cmd_cat, check=True, env={**os.environ, "PYTHONPATH": "."})

    # Décoder continue
    print("\n[6/6] Décodage continue...")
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
    ]
    subprocess.run(cmd_cont, check=True, env={**os.environ, "PYTHONPATH": "."})

    # 6. Fusionner
    print("\n[7/7] Fusion des données...")
    df_cat = pd.read_csv(temp_cat_csv)
    df_cont = pd.read_csv(temp_cont_csv)
    df_full = pd.concat([df_cat, df_cont], axis=1)

    # 7. Sauvegarder
    df_full.to_csv(out_csv, index=False)

    # Nettoyer les fichiers temporaires
    for f in [temp_cat_latents, temp_cont_latents, temp_cat_csv, temp_cont_csv]:
        if os.path.exists(f):
            os.remove(f)

    print("\n" + "=" * 70)
    print(" DÉCODAGE TERMINÉ")
    print("=" * 70)
    print(f"\n Résumé:")
    print(f"   - Latents cat/ord  : {latents_cat.shape}")
    print(f"   - Latents continue : {latents_cont.shape}")
    print(f"   - Données finales  : {df_full.shape}")
    print(f"\n Fichier créé:")
    print(f"   - {out_csv}")

    return df_full


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Decode joint latents into separate cat/ord and continuous data"
    )
    parser.add_argument(
        "--latents_joint_path",
        default="exp/diffusion/run/X_num_train.npy",
        help="Path to joint latents from diffusion",
    )
    parser.add_argument(
        "--joint_config_path",
        default="exp/joint_latents/joint_config.json",
        help="Path to joint config JSON",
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
        "--out_csv",
        default="exp/diffusion/synthetic_data_full.csv",
        help="Output CSV for synthetic data",
    )
    parser.add_argument(
        "--processed_csv",
        default="data/AllSZ_processed_test2.csv",
        help="Path to preprocessed data CSV (for reference)",
    )
    args = parser.parse_args()

    decode_joint_latents(
        latents_joint_path=args.latents_joint_path,
        joint_config_path=args.joint_config_path,
        vae_cat_metrics=args.vae_cat_metrics,
        vae_cont_metrics=args.vae_cont_metrics,
        out_csv=args.out_csv,
        processed_csv=args.processed_csv,
    )
