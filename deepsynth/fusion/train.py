"""deepsynth/fusion/train.py

Train the LatentFusion bidirectional cross-attention module.

The fusion module learns to enrich each VAE latent space (cat/ord and
continuous) with information from the other, by targeting the true
cross-correlation matrix C_real computed once before training by decoding
all latents through the frozen VAE decoders.

Loss = MSE(C_batch, C_real)  +  loss_recon_weight * MSE(z_enriched, z_original)

Unlike maximising -|C|.mean(), this formulation:
- reinforces correlations that truly exist in the real data
- does not create artificial correlations between unrelated variables
- preserves marginal distributions (univariate scores are unchanged)

Training uses cosine annealing LR and gradient clipping (settings from the run config, block fusion).
The best checkpoint (lowest loss across all epochs) is saved.

Module structure:
    1. (checkpoint loading, sizes) – deepsynth/utils/vae_rebuild.py, shared by every stage
    2. (run selection)               – deepsynth/utils/vae_runs.py, shared by every stage
    3. load_frozen_vae()             – load and freeze a VAE for feature decoding
    4. decode_to_features()          – batch-decode latents to feature space
    5. compute_cross_corr()          – compute the cross-correlation matrix C_real
    6. train_fusion()                – main training loop
    7. run alone: python -m deepsynth.fusion.train --config <config> --experiment <experiment folder>
"""

import copy
import json
import re
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch.optim as optim
from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset
from deepsynth.utils import output
from deepsynth.fusion.cross_attention import LatentFusion, decode_cat_features, decode_cont_features

from deepsynth.vae_cat.model import TabVAE as TabVAE_cat
from deepsynth.vae_continue.model import TabVAE as TabVAE_cont, real_presence
from deepsynth.utils.seeding import set_seed
from deepsynth.config import Config
from deepsynth.experiment import Experiment, run_from_command_line
from deepsynth.utils.vae_runs import checkpoint_of, select_best_run
from deepsynth.utils.vae_rebuild import load_state_dict_checked, read_sizes


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def load_frozen_vae(checkpoint_path, train_config_path, processed_csv, TabVAEClass, device):
    """Load a TabVAE with frozen weights, rebuilt exactly as it was trained.

    Reads the train_config.json to recover column lists and cardinalities,
    infers z_dim, hidden_dim, emb_dim (if the weights have an embedding table) and the number of
    mixture components (if they have a mixture head) from the checkpoint weight shapes, instantiates the model, loads the weights strictly,
    and freezes all parameters.

    Args:
        checkpoint_path (str)  : Path to the .pth checkpoint.
        train_config_path (str): Path to the train_config.json saved during VAE training.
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

    # Rebuild the empty network with the sizes stored in the weights file, then fill it.
    # The sizes are NOT taken from the config or from best_vae_config.json: the config only
    # lists candidates and the search picked one, whereas every saved matrix keeps the shape it
    # was trained with. See deepsynth/utils/vae_rebuild.py.
    state = torch.load(checkpoint_path, map_location="cpu")
    sizes = read_sizes(state, n_num=len(continuous_cols))
    print("  Rebuilt with: " + ", ".join(f"{k}={v}" for k, v in sizes.items()))

    model = TabVAEClass(
        n_num=len(continuous_cols),
        cat_cardinalities=get_cards(cat_cols),
        ord_cardinalities=get_cards(ord_cols),
        **sizes,
    )
    load_state_dict_checked(model, state)
    model.eval()
    model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def decode_to_features(z_cat_raw, z_cont_raw, cat_vae, cont_vae, device, batch_size=512, cont_pattern=None,
                       ordinal_expected_level="sigmoid_sum"):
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
        cont_pattern (Tensor | None): The real pattern of missing cells (N, n_num), same rows as the latents, given
            to the continuous decoder (missing_head_input: latent); None as before.
        ordinal_expected_level (str): The number of an ordinal column (cross_attention.decode_cat_features).

    Returns:
        tuple[Tensor, Tensor]:
            x_cat  (N, n_cat + n_ord) : Soft cat/ord feature values (categorical columns, then ordinal).
            x_cont (N, n_num)         : Continuous feature expected values.
    """
    N = z_cat_raw.shape[0]
    x_cont_parts, x_cat_parts = [], []

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        zc = z_cont_raw[start:end].to(device)
        zk = z_cat_raw[start:end].to(device)

        with torch.no_grad():
            pattern = cont_pattern[start:end].to(device) if cont_pattern is not None else None
            x_cont_parts.append(decode_cont_features(cont_vae, zc, pattern).cpu())   # [B, n_num]
            x_cat_parts.append(decode_cat_features(cat_vae, zk, ordinal_expected_level).cpu())   # [B, n_cat + n_ord]

    x_cont = torch.cat(x_cont_parts, dim=0)  # [N, n_num]
    x_cat = torch.cat(x_cat_parts, dim=0)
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


def train_fusion(cfg: Config, experiment: Experiment) -> None:
    """Train the cross-attention fusion of the two latent spaces (LatentFusion).

    Steps:
        1. Load and normalise the cat/ord and continuous latent arrays.
        2. Load both frozen VAE decoders from their best checkpoints.
        3. Decode all real latents to compute C_real (cross-correlation target).
        4. Train LatentFusion with Adam + cosine annealing for fusion.epochs epochs.
           Each batch minimises MSE(C_batch, C_real) + loss_recon_weight * latent reconstruction.
        5. Restore and save the best-epoch weights to fusion_checkpoint.pth (and fusion_config.json).

    Args:
        cfg (Config): The run config (fusion, and vae.categorical_training.ordinal_expected_level).
        experiment (Experiment): The experiment folder (reads the latents and the trained VAEs, writes
            fusion_checkpoint.pth and fusion_config.json in joint_latents/).
    """
    cat_latents_path = experiment.joint_latents_cat
    cont_latents_path = experiment.joint_latents_cont
    output_dir = experiment.joint_dir
    fus = cfg.fusion
    hidden_dim = fus.hidden_dim
    nhead = fus.nhead
    token_dim = fus.token_dim
    max_tokens = fus.max_tokens
    dropout = fus.dropout
    epochs = fus.epochs
    batch_size = fus.batch_size
    lr = fus.lr
    lr_final_ratio = fus.lr_final_ratio
    grad_clip = fus.grad_clip
    loss_recon_weight = fus.loss_recon_weight
    seed = fus.seed
    # the number of an ordinal column, as the categorical VAE's correlation loss (deepsynth/utils/ordinal_level.py)
    ordinal_expected_level = cfg.vae.categorical_training.ordinal_expected_level
    processed_csv = experiment.dataset_csv
    vae_cat_metrics = experiment.vae_cat_metrics
    vae_cont_metrics = experiment.vae_cont_metrics
    vae_cat_model_dir = experiment.vae_cat_models
    vae_cont_model_dir = experiment.vae_cont_models
    vae_cat_train_config = experiment.vae_cat_train_config
    vae_cont_train_config = experiment.vae_cont_train_config

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # [1] Load the raw latents (VAE space, not normalised)
    print("\n[1/5] Loading latents")
    latents_cat = np.load(cat_latents_path)
    latents_cont = np.load(cont_latents_path)
    print(f"  Cat/Ord  : {latents_cat.shape}")
    print(f"  Continue : {latents_cont.shape}")

    # Per-dimension normalisation (must match fusion/encode.py)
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
        vae_cat_checkpoint, vae_cat_train_config, processed_csv, TabVAE_cat, device,
    )
    cont_vae = load_frozen_vae(
        vae_cont_checkpoint, vae_cont_train_config, processed_csv, TabVAE_cont, device,
    )
    print("  ✓ Both VAE decoders loaded (frozen)")

    # The real pattern of missing cells, one row per latent (vae.continuous_training.missing_head_input: latent):
    # the patients are real, so the continuous decoder gets their pattern, the situation it was trained in
    cont_pattern_full = None
    if cont_vae.missing_head_input == "latent":
        with open(vae_cont_train_config) as f:
            cont_cols = json.load(f)["continuous_cols"]
        cont_pattern_full = torch.from_numpy(real_presence(processed_csv, cont_cols))
        if cont_pattern_full.shape[0] != latents_cont.shape[0]:
            raise ValueError(f"{processed_csv} has {cont_pattern_full.shape[0]} patients but the continuous latents "
                             f"{latents_cont.shape[0]}: the pattern of missing cells must have one row per latent.")
        print("  Continuous decoder given the real pattern of missing cells (missing_head_input: latent)")

    # [3] C_real: cross-correlation matrix of the real data, from the RAW latents
    # (before normalisation) because the decoders expect the original VAE space.
    print("\n[3/5] Computing real cross-correlation matrix C_real")
    z_cat_raw_full  = torch.from_numpy(latents_cat).float()
    z_cont_raw_full = torch.from_numpy(latents_cont).float()
    if ordinal_expected_level != "sigmoid_sum":
        print(f"  Ordinal columns given their expected level (ordinal_expected_level: {ordinal_expected_level})")
    x_cat_real, x_cont_real = decode_to_features(
        z_cat_raw_full, z_cont_raw_full, cat_vae, cont_vae, device, cont_pattern=cont_pattern_full,
        ordinal_expected_level=ordinal_expected_level,
    )
    C_real = compute_cross_corr(x_cat_real, x_cont_real).to(device)
    print(f"  C_real shape : {C_real.shape}")
    print(f"  |C_real| mean: {C_real.abs().mean().item():.4f}  max: {C_real.abs().max().item():.4f}")

    # [4] Training
    print("\n[4/5] Training fusion module")
    d_cat  = z_cat_full.shape[1]
    d_cont = z_cont_full.shape[1]

    # Number of columns per side, for the number of tokens
    import json as _json
    with open(vae_cat_train_config)  as _f: _cfg_cat  = _json.load(_f)
    with open(vae_cont_train_config) as _f: _cfg_cont = _json.load(_f)
    n_cat_features  = len(_cfg_cat.get("cat_cols", [])) + len(_cfg_cat.get("ord_cols", []))
    n_cont_features = len(_cfg_cont.get("continuous_cols", []))
    print(f"  Per-feature tokens : n_cat={n_cat_features}, n_cont={n_cont_features}")
    if tuple(C_real.shape) != (n_cat_features, n_cont_features):
        raise ValueError(
            f"C_real is {tuple(C_real.shape)} but the VAEs have {n_cat_features} categorical/ordinal and "
            f"{n_cont_features} continuous columns."
        )

    # One token per feature, but at most max_tokens per side (more features share tokens)
    n_tok_cat = min(n_cat_features, max_tokens)
    n_tok_cont = min(n_cont_features, max_tokens)
    fusion = LatentFusion(
        d_cat=d_cat, d_cont=d_cont, hidden_dim=hidden_dim, nhead=nhead, d_tok=token_dim,
        dropout=dropout, n_tok_cat=n_tok_cat, n_tok_cont=n_tok_cont,
    ).to(device)
    n_params = sum(p.numel() for p in fusion.parameters() if p.requires_grad)
    print(f"  Effective tokens   : n_cat={fusion.n_tok_cat}, n_cont={fusion.n_tok_cont}")
    print(f"  Token dim (d_tok)  : {fusion.d_tok}")
    print(f"  Trainable params   : {n_params:,}")

    # the pattern rides with its latents, so the shuffled batches keep each patient's own pattern
    tensors = (z_cat_full, z_cont_full) if cont_pattern_full is None else (z_cat_full, z_cont_full, cont_pattern_full)
    dataset    = TensorDataset(*tensors)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = optim.Adam(fusion.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * lr_final_ratio)

    print(f"  Epochs: {epochs}, batch_size: {batch_size}, lr: {lr} (cosine → {lr * lr_final_ratio:.2e})")

    best_loss = float("inf")
    best_state = None
    fusion.train()
    bar = output.progress_bar(range(epochs))                           # progress bar: terminal only
    for epoch in bar:
        total_loss = 0.0
        for batch in dataloader:
            batch_cat  = batch[0].to(device)
            batch_cont = batch[1].to(device)
            batch_pattern = batch[2].to(device) if len(batch) == 3 else None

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
                recon_weight=loss_recon_weight,
                cont_pattern=batch_pattern,
                ordinal_expected_level=ordinal_expected_level,
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fusion.parameters(), max_norm=grad_clip)
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        avg_loss = total_loss / len(dataloader)
        if avg_loss < best_loss:
            best_loss = avg_loss
            best_state = copy.deepcopy(fusion.state_dict())
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.6f}  (best: {best_loss:.6f})",
                  file=output.log)                                      # the epoch line: log only
        bar.set_postfix_str(f"loss={avg_loss:.6f} best={best_loss:.6f}")
    bar.close()

    # Restore the weights of the best epoch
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
        "max_tokens": max_tokens,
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


if __name__ == "__main__":
    run_from_command_line(train_fusion)
