import argparse
import os

import numpy as np
import pandas as pd
import torch

from scripts.vae.vae_tabular import TabVAE, infer_missing_rates


def load_metadata_and_cardinalities(processed_path):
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

    X_num = data[continuous_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32) if continuous_cols else None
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

    missing_rates = infer_missing_rates(X_num=X_num, X_cat=X_cat, X_ord=X_ord)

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


def load_state_dict_safe(model: torch.nn.Module, state: dict) -> None:
    model_state = model.state_dict()
    filtered = {}
    for key, value in state.items():
        if key in model_state and model_state[key].shape == value.shape:
            filtered[key] = value
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    if missing or unexpected:
        print(f"Warning: checkpoint load mismatch. Missing={missing}, unexpected={unexpected}")


def decode_latents(
    checkpoint_path,
    latents_path,
    processed_path,
    output_csv,
    hidden_dim=256,
    nhead=8,
    emb_dim=3,
    device=None,
):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    (
        continuous_cols,
        cat_cols,
        ord_cols,
        cat_cardinalities,
        ord_cardinalities,
        meta_row,
        missing_rates,
        ord_values,
    ) = load_metadata_and_cardinalities(processed_path)
    num_missing_rates, cat_missing_rates, ord_missing_rates = missing_rates

    latents = np.load(latents_path)
    if latents.ndim != 2:
        raise ValueError(f"Expected 2D latents array, got shape {latents.shape}")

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
    model = TabVAE(
        n_num=len(continuous_cols),
        cat_cardinalities=cat_cardinalities,
        ord_cardinalities=ord_cardinalities,
        emb_dim=inferred_emb_dim,
        hidden_dim=inferred_hidden_dim,
        z_dim=z_dim,
        nhead=nhead,
    ).to(device)

    load_state_dict_safe(model, state)
    model.eval()

    z = torch.from_numpy(latents.astype(np.float32)).to(device)
    mask_num = None
    if len(continuous_cols) > 0:
        mask_num = torch.ones((z.shape[0], len(continuous_cols)), device=device)

    with torch.no_grad():
        num_out, cat_logits, ord_logits, num_mask_logits, cat_mask_logits, ord_mask_logits = model.decode_from_latent(z, mask_num)

    num_np = num_out.cpu().numpy() if len(continuous_cols) > 0 else np.empty((z.shape[0], 0))

    cat_np = []
    for logits in cat_logits:
        cat_np.append(torch.argmax(logits, dim=1).cpu().numpy())
    cat_np = np.stack(cat_np, axis=1) if cat_np else np.empty((z.shape[0], 0), dtype=np.int64)

    ord_np = []
    for idx, logits in enumerate(ord_logits):
        if idx >= len(ord_values) or ord_values[idx].size == 0:
            ord_np.append(torch.argmax(logits, dim=1).cpu().numpy())
            continue

        values = ord_values[idx].astype(np.float64)
        probs = torch.softmax(logits[:, :values.size], dim=1)
        expected = (probs * torch.from_numpy(values).to(probs.device)).sum(dim=1)
        expected_np = expected.cpu().numpy()

        diffs = np.abs(expected_np[:, None] - values[None, :])
        nearest_idx = diffs.argmin(axis=1)
        ord_np.append(values[nearest_idx])

    ord_np = np.stack(ord_np, axis=1) if ord_np else np.empty((z.shape[0], 0), dtype=np.float64)

    with torch.no_grad():
        num_out, cat_logits, ord_logits, num_mask_logits, cat_mask_logits, ord_mask_logits = model.decode_from_latent(z, mask_num)
        num_mask = torch.bernoulli(torch.sigmoid(num_mask_logits)).cpu().numpy()
        cat_mask = torch.bernoulli(torch.sigmoid(cat_mask_logits)).cpu().numpy()
        ord_mask = torch.bernoulli(torch.sigmoid(ord_mask_logits)).cpu().numpy()

    # NUM
    num_np = num_out.cpu().numpy()
    num_np[num_mask == 0] = np.nan

# CAT
    cat_np = []
    for i, logits in enumerate(cat_logits):
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        preds[cat_mask[:, i] == 0] = -1
        cat_np.append(preds)

    cat_np = np.stack(cat_np, axis=1) if cat_np else np.empty((z.shape[0], 0), dtype=np.int64)

# ORD
    ord_np = []
    for i, logits in enumerate(ord_logits):
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        preds[ord_mask[:, i] == 0] = -1
        ord_np.append(preds)

    ord_np = np.stack(ord_np, axis=1) if ord_np else np.empty((z.shape[0], 0))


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
    parser.add_argument("--checkpoint", default=None, help="Path to .pth checkpoint (auto-selected if not provided)")
    parser.add_argument("--latents", default=None, help="Path to .npy latents file (auto-selected if not provided)")
    parser.add_argument("--processed", default="data/AllSZ_processed_test.csv")
    parser.add_argument("--output", default="AllSZ_synthetic_best.csv")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--emb-dim", type=int, default=3)
    parser.add_argument("--device", default=None)
    parser.add_argument("--metrics_csv", default="exp/vae_run_metrics.csv", help="Metrics CSV to find best run")
    parser.add_argument("--select_best", action="store_true", default=True, help="Use best run from metrics CSV")
    parser.add_argument("--out_prefix", default="exp/vae/vae_model", help="Checkpoint prefix")
    args = parser.parse_args()

    # Auto-select best run if needed
    if args.checkpoint is None or args.latents is None:
        if not os.path.exists(args.metrics_csv):
            raise FileNotFoundError(f"Metrics CSV not found: {args.metrics_csv}")
        
        metrics = pd.read_csv(args.metrics_csv)
        if args.select_best:
            best_row = metrics.loc[metrics['score'].idxmin()]
            run_id = best_row['run']
        else:
            run_id = 1  # fallback to run 1
        
        if args.checkpoint is None:
            args.checkpoint = f"{args.out_prefix}_run{run_id}_vae.pth"
        if args.latents is None:
            args.latents = f"exp/vae/latents/AllSZ_latents_run{run_id}.npy"
    
    for path in (args.checkpoint, args.latents, args.processed):
        if not os.path.exists(path):
            raise FileNotFoundError(path)

    decode_latents(
        checkpoint_path=args.checkpoint,
        latents_path=args.latents,
        processed_path=args.processed,
        output_csv=args.output,
        hidden_dim=args.hidden_dim,
        nhead=args.nhead,
        emb_dim=args.emb_dim,
        device=args.device,
    )

    syn = pd.read_csv(args.output, sep=",", low_memory=False, encoding="utf-8-sig")
    for col in ["bdhi32", "bdhi59"]:
        if col not in syn.columns:
            print(f"Diagnostic skip: {col} not found in synth columns")
            continue
        print(f"syn {col}:")
        print(syn[col].value_counts(dropna=False))

if __name__ == "__main__":
    main()
