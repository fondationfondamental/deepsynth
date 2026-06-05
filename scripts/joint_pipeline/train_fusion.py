"""
Training script for LatentFusion MLP.

This script trains the LatentFusion module to learn interactions between
categorical and continuous latents while preserving information through
reconstruction loss.
"""

import argparse
import json
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset
from cross_attention import LatentFusion

sys.path.insert(0, ".")
from scripts.vae_cat.vae_tabular import TabVAE as TabVAE_cat
from scripts.vae_continue.vae_tabular import TabVAE as TabVAE_cont


def load_state_dict_safe(model, state_dict):
    """Load state dict, skipping keys with shape mismatches."""
    model_dict = model.state_dict()
    filtered = {
        k: v
        for k, v in state_dict.items()
        if k in model_dict and v.shape == model_dict[k].shape
    }
    skipped = [k for k in state_dict if k not in filtered]
    if skipped:
        print(f"  [WARN] Skipped {len(skipped)} keys (shape mismatch or not in model)")
    model_dict.update(filtered)
    model.load_state_dict(model_dict)


def load_frozen_vae(
    checkpoint_path,
    train_config_path,
    best_config_path,
    processed_csv,
    TabVAEClass,
    device,
):
    """Instantiate a TabVAE from config files, load checkpoint, freeze and return it."""
    with open(train_config_path) as f:
        train_cfg = json.load(f)
    with open(best_config_path) as f:
        best_cfg = json.load(f)

    df = pd.read_csv(processed_csv, low_memory=False)
    data = df.iloc[1:]

    cat_cols = train_cfg.get("cat_cols", [])
    ord_cols = train_cfg.get("ord_cols", [])
    continuous_cols = train_cfg.get("continuous_cols", [])

    def get_cards(cols):
        cards = []
        for col in cols:
            vals = pd.to_numeric(data[col], errors="coerce").dropna().astype(int)
            cards.append(int(vals.max()) + 1 if len(vals) > 0 else 2)
        return cards

    model = TabVAEClass(
        n_num=len(continuous_cols),
        cat_cardinalities=get_cards(cat_cols),
        ord_cardinalities=get_cards(ord_cols),
        emb_dim=best_cfg.get("emb_dim", 3),
        hidden_dim=best_cfg.get("hidden_dim", 256),
        z_dim=best_cfg.get("z_dim", 128),
        nhead=best_cfg.get("nhead", 8),
    )
    state = torch.load(checkpoint_path, map_location="cpu")
    load_state_dict_safe(model, state)
    model.eval()
    model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def parse_args():
    parser = argparse.ArgumentParser(description="Train LatentFusion MLP")
    parser.add_argument(
        "--cat_latents",
        default="exp/joint_latents/latents_cat.npy",
        help="Path to categorical latents",
    )
    parser.add_argument(
        "--cont_latents",
        default="exp/joint_latents/latents_cont.npy",
        help="Path to continuous latents",
    )
    parser.add_argument(
        "--output_dir",
        default="exp/joint_latents",
        help="Output directory for trained fusion model",
    )
    parser.add_argument(
        "--hidden_dim",
        type=int,
        default=128,
        help="Hidden dimension for fusion MLP",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.1,
        help="Dropout rate for fusion MLP",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=500,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=256,
        help="Batch size for training",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Learning rate",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Device to use (cuda or cpu)",
    )
    parser.add_argument(
        "--processed_csv",
        default="data/AllSZ_processed_test2.csv",
        help="Processed CSV for cardinality inference",
    )
    parser.add_argument("--vae_cat_checkpoint", default="exp/vae_cat/vae_run2_vae.pth")
    parser.add_argument(
        "--vae_cat_train_config", default="exp/vae_cat/train_config.json"
    )
    parser.add_argument(
        "--vae_cat_best_config", default="exp/vae_cat/best_vae_config.json"
    )
    parser.add_argument(
        "--vae_cont_checkpoint", default="exp/vae_continue/vae_run3_vae.pth"
    )
    parser.add_argument(
        "--vae_cont_train_config", default="exp/vae_continue/train_config.json"
    )
    parser.add_argument(
        "--vae_cont_best_config", default="exp/vae_continue/best_vae_config.json"
    )
    return parser.parse_args()


def train_fusion(
    cat_latents_path,
    cont_latents_path,
    output_dir,
    hidden_dim=128,
    dropout=0.1,
    epochs=100,
    batch_size=256,
    lr=1e-3,
    device="cuda",
    processed_csv="data/AllSZ_processed_test2.csv",
    vae_cat_checkpoint="exp/vae_cat/vae_run2_vae.pth",
    vae_cat_train_config="exp/vae_cat/train_config.json",
    vae_cat_best_config="exp/vae_cat/best_vae_config.json",
    vae_cont_checkpoint="exp/vae_continue/vae_run3_vae.pth",
    vae_cont_train_config="exp/vae_continue/train_config.json",
    vae_cont_best_config="exp/vae_continue/best_vae_config.json",
):
    """Train the LatentFusion module."""
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load latents
    print("\n[1/4] Loading latents")
    latents_cat = np.load(cat_latents_path)
    latents_cont = np.load(cont_latents_path)

    print(f"  Cat/Ord  : {latents_cat.shape}")
    print(f"  Continue : {latents_cont.shape}")

    # Normalize per dimension (mean=0, std=1) — must match encode_joint_latents.py
    cat_mean = latents_cat.mean(axis=0, keepdims=True)
    cat_std = latents_cat.std(axis=0, keepdims=True)
    cat_std = np.where(cat_std < 1e-8, 1.0, cat_std)
    cont_mean = latents_cont.mean(axis=0, keepdims=True)
    cont_std = latents_cont.std(axis=0, keepdims=True)
    cont_std = np.where(cont_std < 1e-8, 1.0, cont_std)

    latents_cat_norm = (latents_cat - cat_mean) / cat_std
    latents_cont_norm = (latents_cont - cont_mean) / cont_std
    print(
        f"  Cat  norm : mean={latents_cat_norm.mean():.4f}, std={latents_cat_norm.std():.4f}"
    )
    print(
        f"  Cont norm : mean={latents_cont_norm.mean():.4f}, std={latents_cont_norm.std():.4f}"
    )

    # Convert to tensors
    z_cat = torch.from_numpy(latents_cat_norm).float()
    z_cont = torch.from_numpy(latents_cont_norm).float()

    # Create dataset and dataloader
    dataset = TensorDataset(z_cat, z_cont)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Initialize fusion module
    print("\n[2/4] Initializing fusion module")
    d_cat = z_cat.shape[1]
    d_cont = z_cont.shape[1]

    fusion = LatentFusion(
        d_cat=d_cat, d_cont=d_cont, hidden_dim=hidden_dim, dropout=dropout
    ).to(device)

    # Load frozen VAE decoders for the correlation loss
    print("  Loading frozen VAE decoders...")
    try:
        cat_vae = load_frozen_vae(
            vae_cat_checkpoint,
            vae_cat_train_config,
            vae_cat_best_config,
            processed_csv,
            TabVAE_cat,
            device,
        )
        cont_vae = load_frozen_vae(
            vae_cont_checkpoint,
            vae_cont_train_config,
            vae_cont_best_config,
            processed_csv,
            TabVAE_cont,
            device,
        )
        print("  ✓ Both VAE decoders loaded (frozen)")
    except Exception as e:
        print(f"  [WARN] Could not load VAE decoders: {e}")
        print("  Falling back to proxy loss (no decoders)")
        cat_vae = None
        cont_vae = None

    # Denorm stats as tensors for decode_from_latent calls
    cat_mean_t = torch.from_numpy(cat_mean).float().to(device)
    cat_std_t = torch.from_numpy(cat_std).float().to(device)
    cont_mean_t = torch.from_numpy(cont_mean).float().to(device)
    cont_std_t = torch.from_numpy(cont_std).float().to(device)

    optimizer = optim.Adam(fusion.parameters(), lr=lr)
    criterion = nn.MSELoss()

    # Training loop
    print("\n[3/4] Training fusion module")
    print(f"  Epochs: {epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Learning rate: {lr}")

    fusion.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for batch_cat, batch_cont in dataloader:
            batch_cat = batch_cat.to(device)
            batch_cont = batch_cont.to(device)

            z_cat_enriched, z_cont_enriched = fusion(batch_cat, batch_cont)

            loss = fusion.compute_loss(
                batch_cat,
                batch_cont,
                z_cat_enriched,
                z_cont_enriched,
                cat_model=cat_vae,
                cont_model=cont_vae,
                cat_denorm=(cat_mean_t, cat_std_t),
                cont_denorm=(cont_mean_t, cont_std_t),
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.6f}")

    # Save trained fusion
    print("\n[4/4] Saving trained fusion module")
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "fusion_state_dict": fusion.state_dict(),
            "d_cat": d_cat,
            "d_cont": d_cont,
            "hidden_dim": hidden_dim,
            "dropout": dropout,
            "epochs_trained": epochs,
        },
        output_path / "fusion_checkpoint.pth",
    )

    # Save config
    config = {
        "d_cat": int(d_cat),
        "d_cont": int(d_cont),
        "hidden_dim": hidden_dim,
        "dropout": dropout,
        "epochs_trained": epochs,
        "checkpoint_path": str(output_path / "fusion_checkpoint.pth"),
    }

    with open(output_path / "fusion_config.json", "w") as f:
        json.dump(config, f, indent=2)

    print(f"  Saved: {output_path / 'fusion_checkpoint.pth'}")
    print(f"  Saved: {output_path / 'fusion_config.json'}")

    print("\nTraining complete!")


if __name__ == "__main__":
    args = parse_args()
    train_fusion(
        cat_latents_path=args.cat_latents,
        cont_latents_path=args.cont_latents,
        output_dir=args.output_dir,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
        processed_csv=args.processed_csv,
        vae_cat_checkpoint=args.vae_cat_checkpoint,
        vae_cat_train_config=args.vae_cat_train_config,
        vae_cat_best_config=args.vae_cat_best_config,
        vae_cont_checkpoint=args.vae_cont_checkpoint,
        vae_cont_train_config=args.vae_cont_train_config,
        vae_cont_best_config=args.vae_cont_best_config,
    )
