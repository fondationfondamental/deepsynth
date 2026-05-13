"""
Training script for LatentFusion MLP.

This script trains the LatentFusion module to learn interactions between
categorical and continuous latents while preserving information through
reconstruction loss.
"""

import argparse
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset
from cross_attention import LatentFusion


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

    # Convert to tensors
    z_cat = torch.from_numpy(latents_cat).float()
    z_cont = torch.from_numpy(latents_cont).float()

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

            # Loss croisée au lieu de la loss identité
            loss = fusion.compute_loss(
                batch_cat,
                batch_cont,
                z_cat_enriched,
                z_cont_enriched,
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
    )
