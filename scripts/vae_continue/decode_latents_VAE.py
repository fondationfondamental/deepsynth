"""scripts/vae_continue/decode_latents_VAE.py

Decode latent vectors back to tabular data using the trained continuous TabVAE.

Reads a .npy latent file produced by run_training.py, passes the vectors through
the trained TabVAE GMM decoder, samples one value per feature from the selected
Gaussian component, and writes a CSV with the same column order and type-metadata
row as the original processed CSV.

Numeric missing values are determined by a calibrated threshold strategy:
for each column the empirical presence rate from the real dataset is used to
set a quantile threshold on the predicted mask probabilities, preserving
the real missing-value rate in the synthetic output.

Pipeline:
    .pth checkpoint + .npy latents + processed CSV
        → infer architecture from checkpoint
        → TabVAE.decode_from_latent()  (returns GMM parameters)
        → sample one GMM component per patient per feature
        → calibrated missing-value mask  →  NaN
        → output CSV  (metadata row + data rows)

Module structure:
    1. load_metadata_and_cardinalities() – parse column types from the processed CSV
    2. load_state_dict_safe()            – shape-safe checkpoint loading
    3. decode_latents()                  – full decoding pipeline
    4. main()                            – CLI entry point
"""

import argparse
import os
import json
import numpy as np
import pandas as pd
import torch

from vae_tabular import TabVAE

# ---------------------------------------------------------------------------
# 1. Metadata and cardinality extraction
# ---------------------------------------------------------------------------


def load_metadata_and_cardinalities(processed_path):
    """Parse a preprocessed CSV to recover column types and category counts.

    Args:
        processed_path (str): Path to the preprocessed CSV file.

    Returns:
        tuple:
            continuous_cols (list[str])      : Names of continuous columns.
            cat_cols (list[str])             : Names of categorical columns.
            ord_cols (list[str])             : Names of ordinal columns.
            cat_cardinalities (list[int])    : Number of classes per cat. col.
            ord_cardinalities (list[int])    : Number of levels per ord. col.
            meta_row (pd.Series)             : Type tag per column (indexed by column name).
            missing_rates (tuple[float,...]) : Placeholder (all zeros) for num / cat / ord missing rates.
            ord_values (list[np.ndarray])    : Unique observed values per ord colums.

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
    # cat_cols = meta_row[meta_row == "cat"].index.tolist()
    # ord_cols = meta_row[meta_row == "ord"].index.tolist()

    cat_cols = []
    ord_cols = []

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
    """Load a checkpoint while skipping shape-mismatched keys.

    Args:
        model (torch.nn.Module): The model to load weights into.
        state (dict): Raw state dict loaded from a .pth file.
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
    train_config_path="exp/vae_continue/train_config.json",
    hidden_dim=256,
    nhead=8,
    emb_dim=3,
    device=None,
):
    """Decode a .npy latents file back to a tabular CSV using a trained TabVAE.

    Steps:
        1. Load column configuration from exp/vae_continue/train_config.json.
        2. Parse the processed CSV to recover cardinalities and metadata.
        3. Load the latent vectors from the .npy file.
        4. Infer model hyperparameters (hidden_dim, emb_dim, z_dim) from the
           checkpoint so the architecture matches exactly.
        5. Run TabVAE.decode_from_latent() on the full latent matrix.
        6. Post-process each modality:
              - Numeric  : apply stochastic mask (missing → NaN).
              - Cat/Ord  : argmax over logits; sentinel or masked → -1.
        7. Reassemble a DataFrame with the same column order as the input and
           prepend the type-metadata row before saving.

    Args:
        checkpoint_path (str) : Path to the .pth model checkpoint.
        latents_path (str)    : Path to the .npy latent vectors (N, z_dim).
        processed_path (str)  : Path to the preprocessed CSV (for metadata).
        output_csv (str)      : Destination path for the decoded CSV.
        hidden_dim (int)      : Fallback hidden dimension (overridden by
                                checkpoint introspection when possible).
        nhead (int)           : Number of transformer attention heads.
        emb_dim (int)         : Fallback embedding dimension (overridden by
                                checkpoint introspection when possible).
        device (str | None)   : Torch device; auto-detected when None.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Step 1: load the column lists saved at training time
    # Using train_config.json guarantees that the column order here matches
    # the order seen by the encoder during training.

    config_path = train_config_path
    with open(config_path) as f:
        cfg = json.load(f)
    continuous_cols = cfg["continuous_cols"]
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
    state = torch.load(checkpoint_path, map_location=device)

    inferred_hidden_dim = hidden_dim
    if "enc.0.weight" in state:
        inferred_hidden_dim = int(state["enc.0.weight"].shape[0])

    z_dim = latents.shape[1]
    # Reconstruct the model with the inferred architecture
    model = TabVAE(
        n_num=len(continuous_cols),
        hidden_dim=inferred_hidden_dim,
        z_dim=z_dim,
        nhead=nhead,
    ).to(device)

    load_state_dict_safe(model, state)
    model.eval()

    # Step 5: decode latent vectors
    z = torch.from_numpy(latents.astype(np.float32)).to(device)
    mask_num = None
    if len(continuous_cols) > 0:
        N = z.shape[0]
        mask_num = (
            torch.ones((N, len(continuous_cols)), device=device)
            if continuous_cols
            else None
        )

    with torch.no_grad():
        (
            num_mu,
            gmm_pi_logits,
            gmm_mus,
            gmm_log_sigmas,
            cat_logits,
            ord_logits,
            num_mask_logits,
            cat_mask_logits,
            ord_mask_logits,
        ) = model.decode_from_latent(z, mask_num)

        if cat_mask_logits:
            cat_probs = torch.sigmoid(torch.cat(cat_mask_logits, dim=1))
            print(
                f"Cat mask probs — min: {cat_probs.min():.4f} | max: {cat_probs.max():.4f} | mean: {cat_probs.mean():.4f}"
            )
        if ord_mask_logits:
            ord_probs = torch.sigmoid(torch.cat(ord_mask_logits, dim=1))
            print(
                f"Ord mask probs — min: {ord_probs.min():.4f} | max: {ord_probs.max():.4f} | mean: {ord_probs.mean():.4f}"
            )

        # Option de génération des masks
        mask_strategy = "calibrated"  # "bernoulli", "probabilistic", ou "calibrated"

        if mask_strategy == "calibrated":
            df_real = pd.read_csv(processed_path, low_memory=False)
            df_data = df_real.iloc[1:]  # Skip metadata row

            num_probs = torch.sigmoid(num_mask_logits)  # (N, n_num)
            cat_probs_list = [torch.sigmoid(l) for l in cat_mask_logits]
            ord_probs_list = [torch.sigmoid(l) for l in ord_mask_logits]

            # --- Numérique ---
            num_mask = np.ones(num_probs.cpu().numpy().shape, dtype=np.float32)
            for j, col in enumerate(continuous_cols):
                if col in df_data.columns:
                    presence_rate = float(
                        pd.to_numeric(df_data[col], errors="coerce").notna().mean()
                    )
                else:
                    presence_rate = 1.0
                col_probs = num_probs[:, j]
                threshold = torch.quantile(col_probs, max(0.0, 1.0 - presence_rate))
                num_mask[:, j] = (col_probs > threshold).float().cpu().numpy()

            # --- Catégoriel ---
            if cat_probs_list:
                cat_probs = torch.cat(cat_probs_list, dim=1)  # (N, n_cat)
                cat_mask = np.ones(cat_probs.cpu().numpy().shape, dtype=np.float32)
                for j, col in enumerate(cat_cols):
                    if col in df_data.columns:
                        presence_rate = float(
                            pd.to_numeric(df_data[col], errors="coerce").notna().mean()
                        )
                    else:
                        presence_rate = 1.0
                    col_probs = cat_probs[:, j]
                    threshold = torch.quantile(col_probs, max(0.0, 1.0 - presence_rate))
                    cat_mask[:, j] = (col_probs > threshold).float().cpu().numpy()
            else:
                cat_mask = np.ones((z.shape[0], 0), dtype=np.float32)

            # --- Ordinal ---
            if ord_probs_list:
                ord_probs = torch.cat(ord_probs_list, dim=1)  # (N, n_ord)
                ord_mask = np.ones(ord_probs.cpu().numpy().shape, dtype=np.float32)
                for j, col in enumerate(ord_cols):
                    if col in df_data.columns:
                        presence_rate = float(
                            pd.to_numeric(df_data[col], errors="coerce").notna().mean()
                        )
                    else:
                        presence_rate = 1.0
                    col_probs = ord_probs[:, j]
                    threshold = torch.quantile(col_probs, max(0.0, 1.0 - presence_rate))
                    ord_mask[:, j] = (col_probs > threshold).float().cpu().numpy()
            else:
                ord_mask = np.ones((z.shape[0], 0), dtype=np.float32)

        elif mask_strategy == "probabilistic":
            # Option A : Probabilités directes (plus doux, pas de forçage 0/1)
            num_mask = torch.sigmoid(num_mask_logits).cpu().numpy()
            cat_mask = (
                torch.sigmoid(torch.cat([logit for logit in cat_mask_logits], dim=1))
                .cpu()
                .numpy()
            )
            ord_mask = (
                torch.sigmoid(torch.cat([logit for logit in ord_mask_logits], dim=1))
                .cpu()
                .numpy()
            )
        else:
            # Bernoulli standard (forçage 0/1, taux variable)
            num_mask = torch.bernoulli(torch.sigmoid(num_mask_logits)).cpu().numpy()
            cat_mask = (
                torch.bernoulli(
                    torch.sigmoid(
                        torch.cat([logit for logit in cat_mask_logits], dim=1)
                    )
                )
                .cpu()
                .numpy()
            )
            ord_mask = (
                torch.bernoulli(
                    torch.sigmoid(
                        torch.cat([logit for logit in ord_mask_logits], dim=1)
                    )
                )
                .cpu()
                .numpy()
            )

    # Step 6: post-process each modality
    # Numeric: sample from GMM (per-feature component selection)
    if len(continuous_cols) > 0:
        N_samples = z.shape[0]
        K = gmm_mus.shape[-1]
        pi = torch.softmax(gmm_pi_logits, dim=-1)        # (N, n_num, K)
        k_idx = torch.multinomial(
            pi.view(-1, K), 1
        ).view(N_samples, len(continuous_cols))           # (N, n_num)
        k_exp    = k_idx.unsqueeze(-1)
        mu_k     = gmm_mus.gather(-1, k_exp).squeeze(-1)
        sigma_k  = torch.exp(gmm_log_sigmas).clamp(1e-4, 1e4).gather(-1, k_exp).squeeze(-1)
        num_np   = torch.distributions.Normal(mu_k, sigma_k).rsample().cpu().numpy()
    else:
        num_np = np.empty((z.shape[0], 0))
    num_np[num_mask == 0] = np.nan

    cat_np = []
    for i, logits in enumerate(cat_logits):
        probs = torch.softmax(logits, dim=1)
        preds = torch.multinomial(probs, num_samples=1).squeeze(1).cpu().numpy()
        missing_token = cat_cardinalities[i]
        preds[preds == missing_token] = -1
        preds[cat_mask[:, i] == 0] = -1
        cat_np.append(preds)

    cat_np = (
        np.stack(cat_np, axis=1)
        if cat_np
        else np.empty((z.shape[0], 0), dtype=np.int64)
    )

    ord_np = []

    for i, logits in enumerate(ord_logits):
        probs = torch.softmax(logits, dim=1)
        cum_probs = torch.cumsum(probs, dim=1)

        u = torch.rand(cum_probs.size(0), 1, device=logits.device)
        preds = (cum_probs < u).sum(dim=1).cpu().numpy()

        preds = preds.astype(int)

        missing_token = ord_cardinalities[i]
        preds[preds == missing_token] = -1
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
    """CLI entry point for decoding continuous VAE latents to a tabular CSV.

    Resolves the checkpoint and latent paths automatically from the run
    metrics CSV when --checkpoint / --latents are not provided, selecting
    the run with the lowest composite score.

    Inputs (CLI args):
        --checkpoint  : Path to the .pth model checkpoint.
        --latents     : Path to the .npy latent file (N, z_dim).
        --processed   : Path to the preprocessed CSV (for column metadata).
        --output      : Destination path for the decoded CSV.
        --metrics_csv : Metrics CSV used for automatic best-run selection.
        --select_best : If set, picks the run with the lowest score.

    Outputs:
        CSV file at --output with a type-metadata row followed by decoded data.
        Numeric values are GMM samples; missing values are replaced by NaN
        using a calibrated quantile threshold per column.
    """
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
    parser.add_argument(
        "--output", default="exp/vae_continue/synth_vae_best_encoded.csv"
    )
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--emb-dim", type=int, default=3)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--metrics_csv",
        default="exp/vae_continue/AllSZ_run_metrics.csv",
        help="Metrics CSV to find best run",
    )
    parser.add_argument(
        "--select_best",
        action="store_true",
        default=True,
        help="Use best run from metrics CSV",
    )
    parser.add_argument("--out_prefix", default="vae_model", help="Checkpoint prefix")
    parser.add_argument(
        "--model_dir",
        default="exp/vae_continue",
        help="Directory produced by run_training.py's --output_dir "
        "(used to locate checkpoints, latents/, and train_config.json "
        "when --checkpoint/--latents/--train_config are not given)",
    )
    parser.add_argument(
        "--train_config",
        default=None,
        help="Path to train_config.json (defaults to <model_dir>/train_config.json)",
    )
    args = parser.parse_args()

    if args.train_config is None:
        args.train_config = f"{args.model_dir}/train_config.json"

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
            args.checkpoint = f"{args.model_dir}/vae_run{run_id}_vae.pth"
        if args.latents is None:
            args.latents = f"{args.model_dir}/latents/AllSZ_latents_run{run_id}.npy"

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
    )


if __name__ == "__main__":
    main()
