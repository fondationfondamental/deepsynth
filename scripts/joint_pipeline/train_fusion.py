"""scripts/joint_pipeline/train_fusion.py

Train the LatentFusion bidirectional cross-attention module.

The fusion module learns to enrich each VAE latent space (cat/ord and
continuous) with information from the other, by targeting the true
cross-correlation matrix C_real computed once before training by decoding
all latents through the frozen VAE decoders.

Loss = MSE(C_batch, C_real)  +  0.05 * MSE(z_enriched, z_original)

Unlike maximising -|C|.mean(), this formulation:
- reinforces correlations that truly exist in the real data
- does not create artificial correlations between unrelated variables
- preserves marginal distributions (univariate scores are unchanged)

Training uses cosine annealing LR and gradient clipping (max_norm=1.0).
The best checkpoint (lowest loss across all epochs) is saved.

Module structure:
    1. load_state_dict_checked()     – strict checkpoint loading (errors on any mismatch)
    2. (run selection)               – scripts/utils/vae_runs.py, shared by every stage
    3. _infer_arch_from_checkpoint() – infer z_dim and hidden_dim from weights
    4. load_frozen_vae()             – load and freeze a VAE for feature decoding
    5. decode_to_features()          – batch-decode latents to feature space
    6. compute_cross_corr()          – compute the cross-correlation matrix C_real
    7. train_fusion()                – main training loop
    8. parse_args() / __main__       – CLI entry point
"""

import argparse
import copy
import json
import re
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch.optim as optim
from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset
from cross_attention import LatentFusion

sys.path.insert(0, ".")
from scripts.vae_cat.vae_tabular import TabVAE as TabVAE_cat
from scripts.vae_continue.vae_tabular import TabVAE as TabVAE_cont
from scripts.utils.vae_runs import checkpoint_of, select_best_run


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def load_state_dict_checked(model, state_dict):
    """Load a checkpoint into a rebuilt VAE and refuse anything that does not match.

    The only layers allowed to be absent from the rebuilt model are the
    training-only auxiliary heads of the cat VAE (aux_heads.*): they are not
    needed to decode. Any other missing layer or shape difference means the VAE
    was rebuilt with the wrong architecture, and decoding with partly random
    weights would be silently wrong, so it is an error.
    """
    model_dict = model.state_dict()
    unexpected = [k for k in state_dict if k not in model_dict and not k.startswith("aux_heads.")]
    mismatched = [k for k in state_dict if k in model_dict and state_dict[k].shape != model_dict[k].shape]
    absent = [k for k in model_dict if k not in state_dict]
    if unexpected or mismatched or absent:
        raise ValueError(
            "The checkpoint does not match the rebuilt VAE "
            f"({len(unexpected)} unexpected, {len(mismatched)} different shape, {len(absent)} missing layers; "
            f"e.g. {(unexpected + mismatched + absent)[:3]}). The VAE was probably rebuilt with a wrong "
            "emb_dim or hidden_dim."
        )
    model.load_state_dict({k: v for k, v in state_dict.items() if k in model_dict})


def _infer_arch_from_checkpoint(checkpoint_path):
    """Infer z_dim and hidden_dim from a VAE checkpoint's weight shapes.

    Reads the fc_mu layer (Linear(hidden_dim, z_dim)) to extract both
    dimensions. The checkpoint is the source of truth — the JSON config may
    be out of sync after a hyperparameter search.

    Args:
        checkpoint_path (str): Path to the .pth checkpoint file.

    Returns:
        tuple[int, int]: (z_dim, hidden_dim).

    Raises:
        ValueError: If z_dim cannot be inferred from any known key.
    """
    state = torch.load(checkpoint_path, map_location="cpu")
    z_dim, hidden_dim = None, None
    # fc_mu : Linear(hidden_dim, z_dim) → shape[0] = z_dim (fiable)
    for key, tensor in state.items():
        if ("enc_mu" in key or "fc_mu" in key) and key.endswith(".weight"):
            z_dim = tensor.shape[0]
            hidden_dim = tensor.shape[1]
            break
    # Fallback : première couche du décodeur — valable seulement si dec_in == z_dim
    # (pas de mask concaténé), donc non utilisé pour vae_continue
    if z_dim is None:
        for key, tensor in state.items():
            if "dec_fc" in key and key.endswith(".0.weight"):
                hidden_dim, z_dim = tensor.shape
                break
    if z_dim is None:
        raise ValueError(f"Cannot infer z_dim from {checkpoint_path}")
    return z_dim, hidden_dim or 256


def load_frozen_vae(checkpoint_path, train_config_path, best_config_path, processed_csv,
                    TabVAEClass, device):
    """Load a TabVAE with frozen weights, rebuilt exactly as it was trained.

    Reads the train_config.json to recover column lists and cardinalities,
    infers z_dim, hidden_dim and emb_dim from the checkpoint weight shapes,
    instantiates the model, loads the weights strictly, and freezes all parameters.

    Args:
        checkpoint_path (str)  : Path to the .pth checkpoint.
        train_config_path (str): Path to the train_config.json saved during VAE training.
        best_config_path (str) : Path to the best_vae_config.json the VAE was trained with.
        processed_csv (str)    : Preprocessed CSV to recover column cardinalities.
        TabVAEClass            : TabVAE class (TabVAE_cat or TabVAE_cont).
        device (torch.device)  : Device to load the model onto.

    Returns:
        nn.Module: Loaded, frozen TabVAE model in eval mode.
    """
    with open(train_config_path) as f:
        train_cfg = json.load(f)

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

    z_dim, hidden_dim = _infer_arch_from_checkpoint(checkpoint_path)
    state = torch.load(checkpoint_path, map_location="cpu")
    with open(best_config_path) as f:
        best_cfg = json.load(f)
    # run_training.py does not pass emb_dim to train_vae, so the weights are the truth. The
    # continuous VAE has no embedding layer at all: its emb_dim has no effect.
    emb_dim = state["embs.0.weight"].shape[1] if "embs.0.weight" in state else best_cfg["emb_dim"]
    print(f"  Rebuilt with: z_dim={z_dim}, hidden_dim={hidden_dim}, emb_dim={emb_dim}")

    model = TabVAEClass(
        n_num=len(continuous_cols),
        cat_cardinalities=get_cards(cat_cols),
        ord_cardinalities=get_cards(ord_cols),
        emb_dim=emb_dim,
        hidden_dim=hidden_dim,
        z_dim=z_dim,
    )
    load_state_dict_checked(model, state)
    model.eval()
    model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def decode_to_features(z_cat_raw, z_cont_raw, cat_vae, cont_vae, device, batch_size=512):
    """Decode raw (un-normalised) VAE latents into feature-space representations.

    Continuous latents are decoded to num_mu (GMM weighted mean). Cat/ord
    latents are decoded to soft expected values (E[class index]) so that all
    features are continuous and comparable for correlation computation.

    Args:
        z_cat_raw  (Tensor): Cat/ord latents in original VAE space, shape (N, d_cat).
        z_cont_raw (Tensor): Continuous latents in original VAE space, shape (N, d_cont).
        cat_vae    (nn.Module): Frozen cat/ord TabVAE.
        cont_vae   (nn.Module): Frozen continuous TabVAE.
        device     (torch.device): Device for inference.
        batch_size (int): Number of samples decoded per forward pass.

    Returns:
        tuple[Tensor, Tensor]:
            x_cat  (N, n_cat_features): Soft cat/ord feature values.
            x_cont (N, n_num)         : Continuous feature expected values.
    """
    N = z_cat_raw.shape[0]
    x_cont_parts, x_cat_parts = [], []

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        zc = z_cont_raw[start:end].to(device)
        zk = z_cat_raw[start:end].to(device)

        with torch.no_grad():
            cont_out = cont_vae.decode_from_latent(zc)
            x_cont_parts.append(cont_out[0].cpu())  # num_mu [B, n_num]

            cat_out = cat_vae.decode_from_latent(zk)
            cat_logits = cat_out[2]   # list of [B, c+1]
            ord_logits = cat_out[3]   # list of [B, c]

            parts = []
            for l in cat_logits:
                if l.dim() < 2 or l.shape[1] == 0:
                    continue
                idx = torch.arange(l.shape[1], dtype=l.dtype, device=l.device)
                parts.append((F.softmax(l, dim=1) * idx).sum(1, keepdim=True))
            for l in ord_logits:
                if l.dim() < 2 or l.shape[1] == 0:
                    continue
                parts.append(torch.sigmoid(l).sum(1, keepdim=True))

            if parts:
                x_cat_parts.append(torch.cat(parts, dim=1).cpu())

    x_cont = torch.cat(x_cont_parts, dim=0)  # [N, n_num]
    x_cat = torch.cat(x_cat_parts, dim=0) if x_cat_parts else torch.zeros(N, 0)
    return x_cat, x_cont


def compute_cross_corr(x_cat, x_cont):
    """Compute the Pearson cross-correlation matrix between cat/ord and continuous features.

    Args:
        x_cat  (Tensor): Shape (N, n_cat_features) – soft cat/ord feature values.
        x_cont (Tensor): Shape (N, n_cont_features) – continuous feature values.

    Returns:
        Tensor: Cross-correlation matrix of shape (n_cat_features, n_cont_features),
                with values in [-1, 1].
    """
    eps = 1e-8
    xc = x_cat - x_cat.mean(0, keepdim=True)
    xk = x_cont - x_cont.mean(0, keepdim=True)
    # Normalise par std
    xc = xc / (xc.std(0, keepdim=True) + eps)
    xk = xk / (xk.std(0, keepdim=True) + eps)
    N = xc.shape[0]
    C = torch.mm(xc.T, xk) / N  # [n_cat, n_cont]
    return C


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------


def train_fusion(
    cat_latents_path,
    cont_latents_path,
    output_dir,
    *,
    processed_csv,
    vae_cat_metrics,
    vae_cont_metrics,
    vae_cat_model_dir,
    vae_cont_model_dir,
    vae_cat_train_config,
    vae_cont_train_config,
    vae_cat_best_config,
    vae_cont_best_config,
    nhead,
    hidden_dim=128,
    dropout=0.1,
    epochs=300,
    batch_size=256,
    lr=3e-4,
    device="cuda",
):
    """Train the LatentFusion cross-attention module.

    Steps:
        1. Load and normalise the cat/ord and continuous latent arrays.
        2. Load both frozen VAE decoders from their best checkpoints.
        3. Decode all real latents to compute C_real (cross-correlation target).
        4. Train LatentFusion with Adam + cosine annealing for `epochs` steps.
           Each batch minimises MSE(C_batch, C_real) + 0.05 * latent reconstruction.
        5. Restore and save the best-epoch weights to fusion_checkpoint.pth.

    Args:
        cat_latents_path (str)       : Path to .npy cat/ord latent array (N, d_cat).
        cont_latents_path (str)      : Path to .npy continuous latent array (N, d_cont).
        output_dir (str)             : Directory for checkpoint and config outputs.
        nhead (int)                  : Attention heads of the cross-attention (must divide hidden_dim and d_tok).
        hidden_dim (int)             : FFN width in LatentFusion (default 128).
        dropout (float)              : Dropout rate (default 0.1).
        epochs (int)                 : Number of training epochs (default 300).
        batch_size (int)             : Mini-batch size (default 256).
        lr (float)                   : Initial learning rate (default 3e-4).
        device (str)                 : Torch device, e.g. "cuda" or "cpu".
        processed_csv (str)          : Preprocessed CSV for cardinality inference.
        vae_cat_metrics (str)        : Metrics CSV for cat/ord VAE checkpoint selection.
        vae_cat_model_dir (str)      : Folder with the cat/ord VAE checkpoints.
        vae_cat_best_config (str)    : best_vae_config.json of the cat/ord VAE (its emb_dim).
        vae_cont_best_config (str)   : best_vae_config.json of the continuous VAE (its emb_dim).
        vae_cont_model_dir (str)     : Folder with the continuous VAE checkpoints.
        vae_cat_train_config (str)   : train_config.json for the cat/ord VAE.
        vae_cont_metrics (str)       : Metrics CSV for continuous VAE checkpoint selection.
        vae_cont_train_config (str)  : train_config.json for the continuous VAE.

    Returns:
        None. Writes fusion_checkpoint.pth and fusion_config.json to output_dir.
    """
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # [1] Charger les latents bruts (espace VAE, non normalisés)
    print("\n[1/5] Loading latents")
    latents_cat = np.load(cat_latents_path)
    latents_cont = np.load(cont_latents_path)
    print(f"  Cat/Ord  : {latents_cat.shape}")
    print(f"  Continue : {latents_cont.shape}")

    # Normalisation par dimension (doit correspondre à encode_joint_latents.py)
    cat_mean = latents_cat.mean(axis=0, keepdims=True)
    cat_std  = latents_cat.std(axis=0, keepdims=True)
    cat_std  = np.where(cat_std < 1e-8, 1.0, cat_std)
    cont_mean = latents_cont.mean(axis=0, keepdims=True)
    cont_std  = latents_cont.std(axis=0, keepdims=True)
    cont_std  = np.where(cont_std < 1e-8, 1.0, cont_std)

    latents_cat_norm  = (latents_cat  - cat_mean)  / cat_std
    latents_cont_norm = (latents_cont - cont_mean) / cont_std

    cat_mean_t  = torch.from_numpy(cat_mean).float().to(device)
    cat_std_t   = torch.from_numpy(cat_std).float().to(device)
    cont_mean_t = torch.from_numpy(cont_mean).float().to(device)
    cont_std_t  = torch.from_numpy(cont_std).float().to(device)

    z_cat_full  = torch.from_numpy(latents_cat_norm).float()
    z_cont_full = torch.from_numpy(latents_cont_norm).float()

    # [2] Load the frozen VAE decoders of the selected runs. Any failure stops the run:
    # the fusion is trained against the real cross-correlation C_real, which needs them.
    print("\n[2/5] Loading frozen VAE decoders")
    cat_run, _ = select_best_run(vae_cat_metrics)
    vae_cat_checkpoint = checkpoint_of(cat_run, vae_cat_model_dir)
    cont_run, _ = select_best_run(vae_cont_metrics)
    vae_cont_checkpoint = checkpoint_of(cont_run, vae_cont_model_dir)
    print(f"  VAE cat/ord run: {cat_run}, continuous run: {cont_run}")
    cat_vae = load_frozen_vae(
        vae_cat_checkpoint, vae_cat_train_config, vae_cat_best_config, processed_csv, TabVAE_cat, device,
    )
    cont_vae = load_frozen_vae(
        vae_cont_checkpoint, vae_cont_train_config, vae_cont_best_config, processed_csv, TabVAE_cont, device,
    )
    print("  ✓ Both VAE decoders loaded (frozen)")

    # [3] C_real: cross-correlation matrix of the real data, from the RAW latents
    # (before normalisation) because the decoders expect the original VAE space.
    print("\n[3/5] Computing real cross-correlation matrix C_real")
    z_cat_raw_full  = torch.from_numpy(latents_cat).float()
    z_cont_raw_full = torch.from_numpy(latents_cont).float()
    x_cat_real, x_cont_real = decode_to_features(
        z_cat_raw_full, z_cont_raw_full, cat_vae, cont_vae, device
    )
    C_real = compute_cross_corr(x_cat_real, x_cont_real).to(device)
    print(f"  C_real shape : {C_real.shape}")
    print(f"  |C_real| mean: {C_real.abs().mean().item():.4f}  max: {C_real.abs().max().item():.4f}")

    # [4] Entraînement
    print("\n[4/5] Training fusion module")
    d_cat  = z_cat_full.shape[1]
    d_cont = z_cont_full.shape[1]

    # Nombre de features per-modality pour les tokens per-feature
    import json as _json
    with open(vae_cat_train_config)  as _f: _cfg_cat  = _json.load(_f)
    with open(vae_cont_train_config) as _f: _cfg_cont = _json.load(_f)
    n_cat_features  = len(_cfg_cat.get("cat_cols", [])) + len(_cfg_cat.get("ord_cols", []))
    n_cont_features = len(_cfg_cont.get("continuous_cols", []))
    print(f"  Per-feature tokens : n_cat={n_cat_features}, n_cont={n_cont_features}")

    fusion = LatentFusion(
        d_cat=d_cat, d_cont=d_cont, hidden_dim=hidden_dim, nhead=nhead, dropout=dropout,
        n_cat_features=n_cat_features, n_cont_features=n_cont_features,
    ).to(device)
    n_params = sum(p.numel() for p in fusion.parameters() if p.requires_grad)
    print(f"  Effective tokens   : n_cat={fusion.n_tok_cat}, n_cont={fusion.n_tok_cont}")
    print(f"  Token dim (d_tok)  : {fusion.d_tok}")
    print(f"  Trainable params   : {n_params:,}")

    dataset    = TensorDataset(z_cat_full, z_cont_full)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = optim.Adam(fusion.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

    print(f"  Epochs: {epochs}, batch_size: {batch_size}, lr: {lr} (cosine → {lr*0.05:.2e})")

    best_loss = float("inf")
    best_state = None
    fusion.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for batch_cat, batch_cont in dataloader:
            batch_cat  = batch_cat.to(device)
            batch_cont = batch_cont.to(device)

            z_cat_e, z_cont_e = fusion(batch_cat, batch_cont)

            loss = fusion.compute_loss(
                z_cat=batch_cat,
                z_cont=batch_cont,
                z_cat_e=z_cat_e,
                z_cont_e=z_cont_e,
                cat_model=cat_vae,
                cont_model=cont_vae,
                cat_denorm=(cat_mean_t, cat_std_t),
                cont_denorm=(cont_mean_t, cont_std_t),
                C_real=C_real,
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fusion.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        avg_loss = total_loss / len(dataloader)
        if avg_loss < best_loss:
            best_loss = avg_loss
            best_state = copy.deepcopy(fusion.state_dict())
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.6f}  (best: {best_loss:.6f})")

    # Restaurer les poids du meilleur epoch
    if best_state is not None:
        fusion.load_state_dict(best_state)
        print(f"  Restored best weights (loss: {best_loss:.6f})")

    # [5] Sauvegarder
    print("\n[5/5] Saving trained fusion module")
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "fusion_state_dict": fusion.state_dict(),
            "d_cat": d_cat,
            "d_cont": d_cont,
            "hidden_dim": hidden_dim,
            "nhead": nhead,
            "d_tok": fusion.d_tok,
            "n_tok_cat": fusion.n_tok_cat,
            "n_tok_cont": fusion.n_tok_cont,
            "n_cat_features": n_cat_features,
            "n_cont_features": n_cont_features,
            "dropout": dropout,
            "epochs_trained": epochs,
        },
        output_path / "fusion_checkpoint.pth",
    )
    config = {
        "d_cat": int(d_cat),
        "d_cont": int(d_cont),
        "hidden_dim": hidden_dim,
        "nhead": nhead,
        "d_tok": int(fusion.d_tok),
        "n_tok_cat": int(fusion.n_tok_cat),
        "n_tok_cont": int(fusion.n_tok_cont),
        "n_cat_features": int(n_cat_features),
        "n_cont_features": int(n_cont_features),
        "dropout": dropout,
        "epochs_trained": epochs,
        "checkpoint_path": str(output_path / "fusion_checkpoint.pth"),
    }
    with open(output_path / "fusion_config.json", "w") as f:
        json.dump(config, f, indent=2)

    print(f"  ✓ {output_path / 'fusion_checkpoint.pth'}")
    print("\nTraining complete!")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    """Parse CLI arguments for the fusion training script.

    Returns:
        argparse.Namespace: Parsed arguments with defaults matching the pipeline.
    """
    parser = argparse.ArgumentParser(description="Train LatentFusion MLP")
    parser.add_argument("--cat_latents",  required=True)
    parser.add_argument("--cont_latents", required=True)
    parser.add_argument("--output_dir",   required=True)
    parser.add_argument("--nhead",        type=int,   required=True)
    parser.add_argument("--hidden_dim",   type=int,   default=128)
    parser.add_argument("--dropout",      type=float, default=0.1)
    parser.add_argument("--epochs",       type=int,   default=300)
    parser.add_argument("--batch_size",   type=int,   default=256)
    parser.add_argument("--lr",           type=float, default=3e-4)
    parser.add_argument("--device",       default="cuda")
    parser.add_argument("--processed_csv",         required=True)
    # The VAE run is selected from the metrics CSVs (scripts/utils/vae_runs.py)
    parser.add_argument("--vae_cat_metrics",       required=True)
    parser.add_argument("--vae_cont_metrics",      required=True)
    parser.add_argument("--vae_cat_model_dir",     required=True)
    parser.add_argument("--vae_cont_model_dir",    required=True)
    parser.add_argument("--vae_cat_train_config",  required=True)
    parser.add_argument("--vae_cont_train_config", required=True)
    parser.add_argument("--vae_cat_best_config",   required=True)
    parser.add_argument("--vae_cont_best_config",  required=True)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_fusion(
        cat_latents_path=args.cat_latents,
        cont_latents_path=args.cont_latents,
        output_dir=args.output_dir,
        nhead=args.nhead,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
        processed_csv=args.processed_csv,
        vae_cat_metrics=args.vae_cat_metrics,
        vae_cat_train_config=args.vae_cat_train_config,
        vae_cont_metrics=args.vae_cont_metrics,
        vae_cat_model_dir=args.vae_cat_model_dir,
        vae_cont_model_dir=args.vae_cont_model_dir,
        vae_cat_best_config=args.vae_cat_best_config,
        vae_cont_best_config=args.vae_cont_best_config,
        vae_cont_train_config=args.vae_cont_train_config,
    )
