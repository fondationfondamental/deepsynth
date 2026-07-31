"""scripts/diffusion/decode_latents_diffusion_cat.py

Decode latent vectors produced by the diffusion model back into synthetic
categorical and ordinal tabular data using a trained cat/ord TabVAE.

This script handles only the categorical and ordinal modalities; continuous
variables are decoded separately by decode_latents_diffusion_cont.py.
It is typically called as a subprocess from decode_joint_latents.py.

Pipeline:
    diffusion latents (.npy, cat/ord block)
        → cat/ord TabVAE decoder  →  (cat_logits, ord_logits)
        → categorical: argmax or multinomial sampling with temperature
        → ordinal: expected-value decoding or multinomial sampling
        → missing-value masking (mask logits → Bernoulli)
        → synthetic encoded CSV export (metadata row + data rows)

Module structure:
    1. load_metadata_and_cardinalities()  – parse column types and cardinalities
    2. load_state_dict_safe()             – safe checkpoint loading
    3. decode_latents()                   – main decoding pipeline
    4. main()                             – CLI entry point
"""

import argparse
import os
import json
import numpy as np
import pandas as pd
import torch

from scripts.vae_cat.vae_tabular import TabVAE

# ---------------------------------------------------------------------------
# 1. Metadata and cardinality extraction
# ---------------------------------------------------------------------------


def load_metadata_and_cardinalities(processed_path):
    """Parse a preprocessed CSV to recover column types and cardinalities.

    Reads the first row of the CSV as type metadata (values: "continue", "cat",
    "ord") and the remaining rows as data. Infers the cardinality of each
    categorical and ordinal column as max_observed_value + 1.

    Args:
        processed_path (str): Path to the preprocessed CSV file.

    Returns:
        tuple:
            continuous_cols (list[str])      : Names of continuous columns.
            cat_cols (list[str])             : Names of categorical columns.
            ord_cols (list[str])             : Names of ordinal columns.
            cat_cardinalities (list[int])    : Number of classes per cat. col.
            ord_cardinalities (list[int])    : Number of levels per ord. col.
            meta_row (pd.Series)             : Type tag per column (indexed by name).
            missing_rates (tuple[float,...]) : Placeholder (all zeros).
            ord_values (list[np.ndarray])    : Unique observed values per ord col.

    Raises:
        ValueError: If the dataset is empty after reading.
    """
    df = pd.read_csv(processed_path, sep=",", low_memory=False, encoding="utf-8-sig")
    if df.empty:
        raise ValueError(f"Processed dataset is empty: {processed_path}")

    meta_row = df.iloc[0].astype(str).str.strip().str.lower()
    data = df.iloc[1:].copy()
    data.columns = df.columns

    continuous_cols = meta_row[meta_row == "continue"].index.tolist()
    cat_cols = meta_row[meta_row == "cat"].index.tolist()
    ord_cols = meta_row[meta_row == "ord"].index.tolist()

    def infer_cardinalities(cols):
        if not cols:
            return []
        block = data[cols].apply(pd.to_numeric, errors="coerce")
        block = block.fillna(-1).astype(np.int64)
        cardinalities = []
        for col in cols:
            values = block[col].to_numpy()
            valid = values[values >= 0]
            cardinalities.append(int(valid.max() + 1) if valid.size > 0 else 0)
        return cardinalities

    cat_cardinalities = infer_cardinalities(cat_cols)
    ord_cardinalities = infer_cardinalities(ord_cols)

    X_num = (
        data[continuous_cols]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=np.float32)
        if continuous_cols
        else None
    )
    X_cat = None
    if cat_cols:
        X_cat = data[cat_cols].apply(pd.to_numeric, errors="coerce")
        X_cat = X_cat.fillna(-1).to_numpy(dtype=np.int64)
    X_ord = None
    ord_values = []
    if ord_cols:
        X_ord_df = data[ord_cols].apply(pd.to_numeric, errors="coerce")
        X_ord = X_ord_df.fillna(-1).to_numpy(dtype=np.int64)
        for col in ord_cols:
            values = X_ord_df[col].dropna().to_numpy(dtype=np.float64)
            ord_values.append(np.unique(values))

    missing_rates = (0.0, 0.0, 0.0)

    return (
        continuous_cols,
        cat_cols,
        ord_cols,
        cat_cardinalities,
        ord_cardinalities,
        meta_row,
        missing_rates,
        ord_values,
    )


# ---------------------------------------------------------------------------
# 2. Safe checkpoint loading
# ---------------------------------------------------------------------------


def load_state_dict_safe(model: torch.nn.Module, state: dict) -> None:
    """Load a checkpoint while silently skipping shape-mismatched keys.

    Allows loading a checkpoint into a model whose architecture was slightly
    modified (e.g., after a hyperparameter change) without crashing. Keys
    whose tensor shapes do not match the current model are ignored.

    Args:
        model (torch.nn.Module): The model to load weights into.
        state (dict): Raw state dict loaded from a .pth file.

    Returns:
        None. Prints a warning if any keys were skipped.
    """
    model_state = model.state_dict()
    filtered = {}
    for key, value in state.items():
        if key in model_state and model_state[key].shape == value.shape:
            filtered[key] = value
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    if missing or unexpected:
        print(
            f"Warning: checkpoint load mismatch. Missing={missing}, unexpected={unexpected}"
        )


# ---------------------------------------------------------------------------
# 3. Core decoding pipeline
# ---------------------------------------------------------------------------


def decode_latents(
    checkpoint_path,
    latents_path,
    processed_path,
    output_csv,
    train_config_path="exp/vae_cat/train_config.json",
    hidden_dim=256,
    nhead=8,
    emb_dim=3,
    device=None,
    sample_cats=False,
    sample_ords=False,
    cat_temp=1.0,
    ord_temp=1.0,
):
    """Decode a .npy latents file back into a cat/ord tabular CSV.

    Loads the cat/ord TabVAE from a checkpoint, runs decode_from_latent() on
    the full latent matrix, then post-processes each modality: categorical
    columns are decoded by argmax or temperature-scaled multinomial sampling;
    ordinal columns use expected-value decoding or multinomial sampling;
    missing-value masks are applied via Bernoulli draws on mask logits.
    The output CSV preserves the same column order and metadata row format
    as the preprocessed input.

    Args:
        checkpoint_path (str) : Path to the .pth model checkpoint.
        latents_path (str)    : Path to the .npy latent vectors (N, z_dim).
        processed_path (str)  : Path to the preprocessed CSV (for metadata).
        output_csv (str)      : Destination path for the decoded CSV.
        hidden_dim (int)      : Fallback hidden dim if not readable from checkpoint.
        nhead (int)           : Number of transformer attention heads.
        emb_dim (int)         : Fallback embedding dim if not readable from checkpoint.
        device (str | None)   : Torch device; auto-detected when None.
        sample_cats (bool)    : If True, sample categories; else use argmax.
        sample_ords (bool)    : If True, sample ordinals; else use expected value.
        cat_temp (float)      : Temperature for categorical sampling.
        ord_temp (float)      : Temperature for ordinal sampling.

    Returns:
        None. Writes the decoded CSV to output_csv.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Step 1: load the column lists saved at training time
    # Using train_config.json guarantees that the column order here matches
    # the order seen by the encoder during training.

    config_path = train_config_path
    with open(config_path) as f:
        cfg = json.load(f)
    continuous_cols = cfg.get("continuous_cols", [])
    cat_cols = cfg["cat_cols"]
    ord_cols = cfg["ord_cols"]

    # Step 2: recover cardinalities from the processed CSV
    (
        _,
        _,
        _,
        cat_cardinalities,
        ord_cardinalities,
        meta_row,
        missing_rates,
        ord_values,
    ) = load_metadata_and_cardinalities(processed_path)
    num_missing_rates, cat_missing_rates, ord_missing_rates = missing_rates

    # Step 3: load latent vectors
    latents = np.load(latents_path)
    if latents.ndim != 2:
        raise ValueError(f"Expected 2D latents array, got shape {latents.shape}")

    # Step 4: introspect the checkpoint to infer parameters
    print(f"[DEBUG] Loading checkpoint from: {checkpoint_path}")
    state = torch.load(checkpoint_path, map_location=device)

    inferred_hidden_dim = hidden_dim
    if "enc.0.weight" in state:
        inferred_hidden_dim = int(state["enc.0.weight"].shape[0])

    inferred_emb_dim = emb_dim
    if "embs.0.weight" in state:
        inferred_emb_dim = int(state["embs.0.weight"].shape[1])
    elif "cat_token_proj.0.weight" in state:
        inferred_emb_dim = int(state["cat_token_proj.0.weight"].shape[1] - 1)

    z_dim = latents.shape[1]
    # Reconstruct the model with the inferred architecture
    model = TabVAE(
        n_num=len(continuous_cols),
        cat_cardinalities=cat_cardinalities,
        ord_cardinalities=ord_cardinalities,
        emb_dim=inferred_emb_dim,
        hidden_dim=inferred_hidden_dim,
        z_dim=z_dim,
        nhead=nhead,
    ).to(device)

    print(f"[DEBUG] Model type: {type(model)}")
    print(f"[DEBUG] Model class: {model.__class__}")
    print(f"[DEBUG] Model params: {sum(p.numel() for p in model.parameters())}")
    print(f"[DEBUG] Checkpoint keys: {len(state)}")

    load_state_dict_safe(model, state)
    model.eval()

    # Step 5: decode latent vectors
    z = torch.from_numpy(latents.astype(np.float32)).to(device)
    mask_num = None
    if len(continuous_cols) > 0:
        mask_num = torch.ones((z.shape[0], len(continuous_cols)), device=device)

    with torch.no_grad():
        (
            num_out,
            cat_logits,
            ord_logits,
            num_mask_logits,
            cat_mask_logits,
            ord_mask_logits,
        ) = model.decode_from_latent(z, mask_num)

        num_mask = torch.bernoulli(torch.sigmoid(num_mask_logits)).cpu().numpy()
        cat_mask = (
            torch.bernoulli(
                torch.sigmoid(torch.cat([logit for logit in cat_mask_logits], dim=1))
            )
            .cpu()
            .numpy()
        )
        ord_mask = (
            torch.bernoulli(
                torch.sigmoid(torch.cat([logit for logit in ord_mask_logits], dim=1))
            )
            .cpu()
            .numpy()
        )

    # Step 6: post-process each modality
    num_np = (
        num_out.cpu().numpy() if len(continuous_cols) > 0 else np.empty((z.shape[0], 0))
    )
    num_np[num_mask == 0] = np.nan

    cat_np = []
    for i, logits in enumerate(cat_logits):
        missing_token = cat_cardinalities[i]
        # Zero out missing-token logit before sampling so it can't be selected
        logits_valid = logits.clone()
        logits_valid[:, missing_token] = -1e9
        if sample_cats:
            probs = torch.softmax(logits_valid / cat_temp, dim=1)
            preds = torch.multinomial(probs, num_samples=1).squeeze(1).cpu().numpy()
        else:
            preds = torch.argmax(logits_valid, dim=1).cpu().numpy()
        preds[cat_mask[:, i] == 0] = -1
        cat_np.append(preds)

    cat_np = (
        np.stack(cat_np, axis=1)
        if cat_np
        else np.empty((z.shape[0], 0), dtype=np.int64)
    )

    ord_np = []
    for i, logits in enumerate(ord_logits):
        missing_token = ord_cardinalities[i]
        logits_valid = logits[:, :missing_token]  # keep only valid ordinal classes
        if sample_ords:
            probs = torch.softmax(logits_valid / ord_temp, dim=1)
            preds = torch.multinomial(probs, num_samples=1).squeeze(1).cpu().numpy()
        else:
            # Expected-value decoding: E[class] = Σ prob_i * i, then round
            probs = torch.softmax(logits_valid / ord_temp, dim=1)
            class_ids = torch.arange(logits_valid.size(1), device=logits.device).float()
            preds = torch.round((probs * class_ids).sum(dim=1)).long().cpu().numpy()
            preds = np.clip(preds, 0, missing_token - 1)
        preds[ord_mask[:, i] == 0] = -1
        ord_np.append(preds)

    ord_np = np.stack(ord_np, axis=1) if ord_np else np.empty((z.shape[0], 0))

    # Step 7: reassemble and save
    df_out = pd.concat(
        [
            pd.DataFrame(num_np, columns=continuous_cols),
            pd.DataFrame(cat_np, columns=cat_cols),
            pd.DataFrame(ord_np, columns=ord_cols),
        ],
        axis=1,
    )

    meta_export = meta_row.reindex(df_out.columns).fillna("").to_frame().T
    df_export = pd.concat([meta_export, df_out], ignore_index=True)
    df_export.to_csv(output_csv, index=False, encoding="utf-8-sig")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Path to .pth checkpoint (auto-selected if not provided)",
    )
    parser.add_argument(
        "--latents",
        default=None,
        help="Path to .npy latents file (auto-selected if not provided)",
    )
    parser.add_argument("--processed", default="data/BP_processed.csv")
    parser.add_argument("--output", default="exp/vae_cat/synth_vae_best_encoded.csv")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--emb-dim", type=int, default=3)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--metrics_csv",
        default="AllSZ_run_metrics.csv",
        help="Metrics CSV to find best run",
    )
    parser.add_argument(
        "--select_best",
        action="store_true",
        default=True,
        help="Use best run from metrics CSV",
    )
    parser.add_argument("--out_prefix", default="vae_model", help="Checkpoint prefix")
    parser.add_argument("--sample_cats", action="store_true", default=False)
    parser.add_argument("--sample_ords", action="store_true", default=False)
    parser.add_argument("--cat_temp", type=float, default=1.0)
    parser.add_argument("--ord_temp", type=float, default=1.0)
    parser.add_argument(
        "--train_config",
        default="exp/vae_cat/train_config.json",
        help="Path to train_config.json written by run_training.py's --output_dir",
    )
    args = parser.parse_args()

    if args.checkpoint is None or args.latents is None:
        if not os.path.exists(args.metrics_csv):
            raise FileNotFoundError(f"Metrics CSV not found: {args.metrics_csv}")

        metrics = pd.read_csv(args.metrics_csv)
        if args.select_best:
            best_row = metrics.loc[metrics["score"].idxmin()]
            run_id = best_row["run"]
        else:
            run_id = 1

        if args.checkpoint is None:
            args.checkpoint = f"vae_run{run_id}_vae.pth"
        if args.latents is None:
            args.latents = f"exp/vae_cat/latents/AllSZ_latents_run{run_id}.npy"

    for path in (args.checkpoint, args.latents, args.processed):
        if not os.path.exists(path):
            raise FileNotFoundError(path)

    decode_latents(
        checkpoint_path=args.checkpoint,
        latents_path=args.latents,
        processed_path=args.processed,
        output_csv=args.output,
        train_config_path=args.train_config,
        hidden_dim=args.hidden_dim,
        nhead=args.nhead,
        emb_dim=args.emb_dim,
        device=args.device,
        sample_cats=args.sample_cats,
        sample_ords=args.sample_ords,
        cat_temp=args.cat_temp,
        ord_temp=args.ord_temp,
    )


if __name__ == "__main__":
    main()
