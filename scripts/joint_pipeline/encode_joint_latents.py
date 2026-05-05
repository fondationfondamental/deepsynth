"""
Encode cat/ord et continue séparément puis concatène les latents.
"""

import argparse
import numpy as np
import pandas as pd
import json
import sys
import os
import torch

# Ajouter les chemins
sys.path.insert(0, "scripts/vae_cat")
sys.path.insert(0, "scripts/vae_continue")
sys.path.insert(0, "scripts/joint_pipeline")

from cross_attention import CrossAttentionFusion


def get_best_checkpoint(metrics_csv):
    """Lit le CSV de métriques et retourne le chemin du meilleur checkpoint."""
    df = pd.read_csv(metrics_csv)
    valid_runs = df[df["beta_ok"] == True]
    if len(valid_runs) == 0:
        raise ValueError(f"No valid runs found in {metrics_csv}")
    best_run = valid_runs.loc[valid_runs["score"].idxmin()]
    latents_file = best_run["latents_file"]

    import re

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
    print(f"  Latents: {latents_file}")

    return checkpoint, latents_file


def encode_joint_latents(
    data_csv="data/AllSZ_processed_test2.csv",
    vae_cat_metrics="exp/vae_cat/AllSZ_run_metrics.csv",
    vae_cont_metrics="exp/vae_continue/AllSZ_run_metrics.csv",
    out_dir="exp/joint_latents",
    use_cross_attention=True,
    nhead=8,
    dropout=0.1,
):
    """
    Encode cat/ord et continue séparément puis joint avec cross-attention.

    Args:
        data_csv: Chemin vers les données preprocessed
        vae_cat_metrics: CSV avec les métriques des runs VAE cat/ord
        vae_cont_metrics: CSV avec les métriques des runs VAE continue
        out_dir: Dossier de sortie pour les latents joints
        use_cross_attention: Appliquer la cross-attention avant concaténation
        nhead: Nombre de têtes d'attention (si cross-attention activée)
        dropout: Taux de dropout (si cross-attention activée)

    Outputs:
        - latents_cat.npy    : (N, z_dim_cat)
        - latents_cont.npy   : (N, z_dim_cont)
        - latents_joint.npy  : (N, z_dim_cat + z_dim_cont)
        - joint_config.json  : métadonnées (z_dim_cat, z_dim_cont, etc.)
    """
    os.makedirs(out_dir, exist_ok=True)

    print("\n" + "=" * 70)
    print("ENCODAGE ET JOINTURE DES LATENTS")
    print("=" * 70)

    # 1. Trouver les meilleurs checkpoints
    print("\n[1/4] Sélection des meilleurs runs...")
    vae_cat_checkpoint, cat_latents_file = get_best_checkpoint(vae_cat_metrics)
    vae_cont_checkpoint, cont_latents_file = get_best_checkpoint(vae_cont_metrics)

    # 2. Copier les latents existants
    print("\n[2/4] Copie des latents cat/ord...")
    import shutil

    shutil.copy(cat_latents_file, f"{out_dir}/latents_cat.npy")
    print(f"  ✓ {cat_latents_file} → {out_dir}/latents_cat.npy")

    print("\n[3/4] Copie des latents continue...")
    shutil.copy(cont_latents_file, f"{out_dir}/latents_cont.npy")
    print(f"  ✓ {cont_latents_file} → {out_dir}/latents_cont.npy")

    # 4. Charger les latents
    print("\n[4/5] Chargement des latents...")
    latents_cat_arr = np.load(f"{out_dir}/latents_cat.npy")
    latents_cont_arr = np.load(f"{out_dir}/latents_cont.npy")

    if latents_cat_arr.shape[0] != latents_cont_arr.shape[0]:
        raise ValueError(
            f"Mismatch: cat has {latents_cat_arr.shape[0]} samples, "
            f"cont has {latents_cont_arr.shape[0]} samples"
        )

    print(f"  Cat/Ord  : {latents_cat_arr.shape}")
    print(f"  Continue : {latents_cont_arr.shape}")

    # 5. Appliquer la cross-attention si activée
    if use_cross_attention:
        print("\n[5/5] Application de la cross-attention")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Convertir en tenseurs
        z_cat = torch.from_numpy(latents_cat_arr).float().to(device)
        z_cont = torch.from_numpy(latents_cont_arr).float().to(device)

        # Créer le module de cross-attention
        d_cat = z_cat.shape[1]
        d_cont = z_cont.shape[1]
        cross_attn = CrossAttentionFusion(
            d_cat=d_cat, d_cont=d_cont, nhead=nhead, dropout=dropout
        ).to(device)

        # Appliquer la cross-attention
        cross_attn.eval()
        with torch.no_grad():
            z_cat_enriched, z_cont_enriched = cross_attn(z_cat, z_cont)

        # Reconvertir en numpy
        latents_cat_enriched = z_cat_enriched.cpu().numpy()
        latents_cont_enriched = z_cont_enriched.cpu().numpy()

        print(f"  Cross-attention appliquée (nhead={nhead})")
        print(f"  Cat enriched  : {latents_cat_enriched.shape}")
        print(f"  Cont enriched : {latents_cont_enriched.shape}")

        # Concaténer les latents enrichis
        latents_joint = np.concatenate(
            [latents_cat_enriched, latents_cont_enriched], axis=1
        )
    else:
        print("\n[5/5] Concaténation simple (sans cross-attention)...")
        latents_joint = np.concatenate([latents_cat_arr, latents_cont_arr], axis=1)

    np.save(f"{out_dir}/latents_joint.npy", latents_joint)
    print(f"  Latents joints : {latents_joint.shape}")

    # 6. Sauvegarder config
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

    print("\n" + "=" * 70)
    print("ENCODAGE TERMINÉ")
    print("=" * 70)
    print(f"\n Résumé:")
    print(f"   - Cat/Ord  : {latents_cat_arr.shape}")
    print(f"   - Continue : {latents_cont_arr.shape}")
    print(f"   - Joint    : {latents_joint.shape}")
    print(f"\n Fichiers créés:")
    print(f"   - {out_dir}/latents_cat.npy")
    print(f"   - {out_dir}/latents_cont.npy")
    print(f"   - {out_dir}/latents_joint.npy")
    print(f"   - {out_dir}/joint_config.json")

    return latents_joint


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
        default=True,
        help="Apply cross-attention before concatenation (default: True)",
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
        help="Number of attention heads (default: 8)",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.1,
        help="Dropout rate for cross-attention (default: 0.1)",
    )
    args = parser.parse_args()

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
