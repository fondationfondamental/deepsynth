import argparse
import os
from typing import List, Optional

import numpy as np
import pandas as pd
import torch
import json

from scripts.vae_continue.vae_tabular import TabVAE

DEFAULT_PARENT_DIR = "exp/diffusion_latent_test_run4"
DEFAULT_LATENT_DIR = "exp/diffusion_latent_test_run4/vae_latents_dataset"
DEFAULT_CHECKPOINT = "vae_test_run4_vae.pth"
DEFAULT_OUT_CSV = "exp/Face_BP/synth_diffusion_run4_encoded.csv"
DEFAULT_PROCESSED = "data/AllSZ_processed_test2.csv"


def _parse_int_list(value: str) -> List[int]:
    if value is None or value == "":
        return []
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def _cardinalities(data: pd.DataFrame, cols):
    cards = []
    for col in cols:
        vals = pd.to_numeric(data[col], errors="coerce")
        vals = vals.dropna().astype(int).values
        cards.append(int(vals.max()) + 1 if len(vals) > 0 else 0)
    return cards


def _allowed_values(data: pd.DataFrame, cols):
    allowed = []
    for col in cols:
        vals = pd.to_numeric(data[col], errors="coerce")
        vals = vals.dropna().astype(int)
        vals = vals[vals != -1]
        allowed.append(set(vals.tolist()))
    return allowed


def infer_schema_from_processed(csv_path: str):
    raw = pd.read_csv(csv_path, header=0, low_memory=False)
    metadata_row = raw.iloc[0].astype(str).str.lower().str.strip()
    metadata = pd.Series(metadata_row.values, index=raw.columns)
    data = raw.iloc[1:].copy()
    continuous_cols = metadata[metadata == "continue"].index.tolist()
    cat_cols = metadata[metadata == "cat"].index.tolist()
    ord_cols = metadata[metadata == "ord"].index.tolist()
    return (
        len(continuous_cols),
        _cardinalities(data, cat_cols),
        _cardinalities(data, ord_cols),
    )


def infer_allowed_ord_values(csv_path: str):
    raw = pd.read_csv(csv_path, header=0, low_memory=False)
    metadata_row = raw.iloc[0].astype(str).str.lower().str.strip()
    metadata = pd.Series(metadata_row.values, index=raw.columns)
    data = raw.iloc[1:].copy()
    ord_cols = metadata[metadata == "ord"].index.tolist()
    return _allowed_values(data, ord_cols)


def load_state_dict_safe(model: torch.nn.Module, state: dict) -> None:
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


def get_column_names_from_processed(csv_path: str):
    raw = pd.read_csv(csv_path, header=0, low_memory=False)
    metadata_row = raw.iloc[0].astype(str).str.lower().str.strip()
    metadata = pd.Series(metadata_row.values, index=raw.columns)
    continuous_cols = metadata[metadata == "continue"].index.tolist()
    cat_cols = metadata[metadata == "cat"].index.tolist()
    ord_cols = metadata[metadata == "ord"].index.tolist()
    return continuous_cols, cat_cols, ord_cols


def decode_latents(
    latents: np.ndarray,
    model: TabVAE,
    device: torch.device,
    cat_cardinalities=None,
    ord_cardinalities=None,
    sample_cats: bool = False,
    sample_ords: bool = False,
    cat_temp: float = 1.0,
    ord_temp: float = 1.0,
    processed_csv: str = None,
    continuous_cols: list = None,
    cat_cols: list = None,
    ord_cols: list = None,
):
    model.eval()
    with torch.no_grad():
        z = torch.from_numpy(latents.astype(np.float32)).to(device)
        mask_num = None
        if getattr(model, "n_num", 0) > 0:
            mask_num = torch.ones((z.size(0), model.n_num), device=device)
        (
            num_mu,
            num_logvar,
            cat_logits,
            ord_logits,
            num_mask_logits,
            cat_mask_logits,
            ord_mask_logits,
        ) = model.decode_from_latent(z, mask_num)

        # Sample from N(num_mu, exp(num_logvar)) to preserve variance
        if num_logvar is not None:
            num_std = torch.exp(0.5 * num_logvar)
            eps = torch.randn_like(num_mu)
            num_sample = num_mu + eps * num_std
            num_np = num_sample.cpu().numpy()
        else:
            num_np = num_mu.cpu().numpy()

        # Use calibrated mask strategy (same as VAE decoder)
        if (
            num_mask_logits is not None
            and processed_csv is not None
            and continuous_cols is not None
        ):
            import pandas as pd

            df_real = pd.read_csv(processed_csv, low_memory=False)
            df_data = df_real.iloc[1:]  # Skip metadata row

            num_probs = torch.sigmoid(num_mask_logits)
            mask_num_np = np.ones(num_probs.cpu().numpy().shape, dtype=np.float32)

            for j, col in enumerate(continuous_cols):
                if j >= num_probs.shape[1]:
                    break
                if col in df_data.columns:
                    presence_rate = float(
                        pd.to_numeric(df_data[col], errors="coerce").notna().mean()
                    )
                else:
                    presence_rate = 1.0
                col_probs = num_probs[:, j]
                threshold = torch.quantile(col_probs, max(0.0, 1.0 - presence_rate))
                mask_num_np[:, j] = (col_probs > threshold).float().cpu().numpy()

            num_np = num_np.copy()
            num_np[mask_num_np == 0] = np.nan
        elif num_mask_logits is not None:
            # Fallback to Bernoulli if no processed_csv provided
            mask_num_probs = torch.sigmoid(num_mask_logits)
            mask_num_np = (
                torch.bernoulli(mask_num_probs).cpu().numpy().astype(np.float32)
            )
            num_np = num_np.copy()
            num_np[mask_num_np < 0.5] = np.nan
        if cat_logits:
            if sample_cats:
                cat_cols = []
                for logits in cat_logits:
                    probs = torch.softmax(logits / cat_temp, dim=1)
                    cat_cols.append(torch.multinomial(probs, num_samples=1).squeeze(1))
                cat_np = torch.stack(cat_cols, dim=1).cpu().numpy()
            else:
                cat_np = (
                    torch.stack(
                        [torch.argmax(logits, dim=1) for logits in cat_logits], dim=1
                    )
                    .cpu()
                    .numpy()
                )
            if cat_cardinalities:
                for i, card in enumerate(cat_cardinalities):
                    if i >= cat_np.shape[1]:
                        break
                    cat_np[:, i] = np.where(cat_np[:, i] == card, -1, cat_np[:, i])
            if cat_mask_logits:
                cat_np = cat_np.copy()
                mask_logits = torch.cat([logit for logit in cat_mask_logits], dim=1)
                mask_np = (
                    torch.bernoulli(torch.sigmoid(mask_logits))
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )
                if mask_np.shape[1] == cat_np.shape[1]:
                    cat_np[mask_np < 0.5] = -1
        else:
            cat_np = np.empty((num_np.shape[0], 0), dtype=np.int64)

        if ord_logits:
            ord_cols = []
            for i, logits in enumerate(ord_logits):
                probs = torch.softmax(logits / ord_temp, dim=1)
                if ord_cardinalities and i < len(ord_cardinalities):
                    card = ord_cardinalities[i]
                    valid_probs = probs[:, :card]
                    denom = valid_probs.sum(dim=1, keepdim=True).clamp_min(1e-8)
                    valid_probs = valid_probs / denom
                else:
                    valid_probs = probs

                if sample_ords:
                    sampled = torch.multinomial(valid_probs, num_samples=1).squeeze(1)
                    ord_cols.append(sampled)
                else:
                    class_ids = torch.arange(
                        valid_probs.size(1), device=logits.device
                    ).float()
                    expected = (valid_probs * class_ids.unsqueeze(0)).sum(dim=1)
                    rounded = torch.round(expected).to(torch.int64)
                    if ord_cardinalities and i < len(ord_cardinalities):
                        rounded = torch.clamp(rounded, 0, ord_cardinalities[i] - 1)
                    ord_cols.append(rounded)

            ord_np = torch.stack(ord_cols, dim=1).cpu().numpy()
            if ord_mask_logits:
                ord_np = ord_np.copy()
                for i, logits in enumerate(ord_mask_logits):
                    if i >= ord_np.shape[1]:
                        break
                    probs = torch.sigmoid(logits.squeeze(1))
                    mask_np = torch.bernoulli(probs).cpu().numpy().astype(np.float32)
                    ord_np[mask_np < 0.5, i] = -1
        else:
            ord_np = np.empty((num_np.shape[0], 0), dtype=np.int64)

    return num_np, cat_np, ord_np


def _resolve_latents(
    parent_dir: Optional[str],
    latent_dir: Optional[str],
    split: str,
    latents_path: Optional[str],
) -> str:
    if latents_path:
        return latents_path
    if parent_dir:
        candidate = os.path.join(parent_dir, "X_num_train.npy")
        if os.path.exists(candidate):
            return candidate
        raise FileNotFoundError(
            f"Expected diffusion samples at {candidate}. Run run_diffusion.py first or pass --latents/--latent_dir."
        )
    if latent_dir:
        return os.path.join(latent_dir, f"X_num_{split}.npy")
    raise ValueError(
        "No latent path found; provide --latents, --parent_dir, or --latent_dir."
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--best_vae_json",
        default=None,
        help="JSON with best VAE run (checkpoint/params).",
    )
    p.add_argument(
        "--best_diffusion_json", default=None, help="JSON with best diffusion params."
    )
    p.add_argument("--parent_dir", default=DEFAULT_PARENT_DIR)
    p.add_argument("--latent_dir", default=DEFAULT_LATENT_DIR)
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--latents", default=None, help="Override latent .npy path")
    p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    p.add_argument("--out_csv", default=DEFAULT_OUT_CSV)
    p.add_argument("--processed_csv", default=DEFAULT_PROCESSED)
    p.add_argument("--n_num", type=int, default=None)
    p.add_argument("--cat_cardinalities", default="")
    p.add_argument("--ord_cardinalities", default="")
    p.add_argument("--z_dim", type=int, default=None)
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--nhead", type=int, default=8)
    p.add_argument("--emb_dim", type=int, default=3)
    p.add_argument(
        "--allow_unseen_ord",
        action="store_true",
        help="Allow ordinal categories not present in real data",
    )
    p.add_argument(
        "--sample_cats",
        action="store_true",
        help="Sample categorical outputs from softmax instead of argmax",
    )
    p.add_argument(
        "--sample_ords",
        action="store_true",
        help="Sample ordinal outputs from softmax instead of expected-value rounding",
    )
    p.add_argument(
        "--cat_temp",
        type=float,
        default=1.5,
        help="Softmax temperature for categorical sampling",
    )
    p.add_argument(
        "--ord_temp",
        type=float,
        default=1.5,
        help="Softmax temperature for ordinal sampling",
    )
    p.add_argument("--device", default=("cuda" if torch.cuda.is_available() else "cpu"))
    args = p.parse_args()

    if args.best_vae_json:
        with open(args.best_vae_json, "r", encoding="utf-8") as f:
            best_vae = json.load(f)
        checkpoint = best_vae.get("checkpoint_file")
        if not checkpoint:
            raise ValueError("best_vae_json must include 'checkpoint_file'.")
        args.checkpoint = checkpoint
        if args.z_dim is None and best_vae.get("z_dim") is not None:
            args.z_dim = int(best_vae["z_dim"])
        if args.emb_dim == 3 and best_vae.get("emb_dim") is not None:
            args.emb_dim = int(best_vae["emb_dim"])
        if args.hidden_dim == 128 and best_vae.get("hidden_dim") is not None:
            args.hidden_dim = int(best_vae["hidden_dim"])
        if args.nhead == 8 and best_vae.get("nhead") is not None:
            args.nhead = int(best_vae["nhead"])

    if args.best_diffusion_json:
        with open(args.best_diffusion_json, "r", encoding="utf-8") as f:
            best_diff = json.load(f)
        if best_diff.get("sample_cats"):
            args.sample_cats = True
        if best_diff.get("sample_ords"):
            args.sample_ords = True
        if best_diff.get("cat_temp") is not None:
            args.cat_temp = float(best_diff["cat_temp"])
        if best_diff.get("ord_temp") is not None:
            args.ord_temp = float(best_diff["ord_temp"])

    latents_path = _resolve_latents(
        args.parent_dir, args.latent_dir, args.split, args.latents
    )
    latents = np.load(latents_path)
    # No inverse whitening needed - latents are already in VAE space
    print("[INFO] No whitening applied - latents are in raw VAE space")

    # Rescale latents to match target variance (std=1.0)
    # Diffusion tends to generate latents with excessive variance
    current_std = latents.std()
    target_std = 1.0
    if (
        current_std > target_std * 1.2
    ):  # Only rescale if variance is significantly higher
        scale_factor = target_std / current_std
        latents = latents * scale_factor
        print(
            f"[INFO] Rescaled latents: std {current_std:.4f} -> {latents.std():.4f} (factor: {scale_factor:.4f})"
        )
    else:
        print(f"[INFO] Latent std={current_std:.4f} is acceptable, no rescaling needed")

    cat_cardinalities = _parse_int_list(args.cat_cardinalities)
    ord_cardinalities = _parse_int_list(args.ord_cardinalities)

    if args.n_num is None or not cat_cardinalities and not ord_cardinalities:
        n_num, cat_inferred, ord_inferred = infer_schema_from_processed(
            args.processed_csv
        )
        if args.n_num is None:
            # Use the number of continuous columns from the processed CSV
            args.n_num = n_num
        # Force empty cat/ord to match VAE training config (continuous only)
        if not cat_cardinalities:
            cat_cardinalities = []
        if not ord_cardinalities:
            ord_cardinalities = []
        print(
            f"[INFO] Using VAE config: n_num={args.n_num}, n_cat={len(cat_cardinalities)}, n_ord={len(ord_cardinalities)}"
        )

    if args.z_dim is None:
        args.z_dim = int(latents.shape[1])

    model = TabVAE(
        n_num=args.n_num,
        cat_cardinalities=cat_cardinalities,
        ord_cardinalities=ord_cardinalities,
        emb_dim=args.emb_dim,
        hidden_dim=args.hidden_dim,
        z_dim=args.z_dim,
        nhead=args.nhead,
    ).to(args.device)

    state = torch.load(args.checkpoint, map_location=args.device)
    load_state_dict_safe(model, state)

    # Get column names for calibrated mask strategy
    continuous_cols, cat_cols_list, ord_cols_list = get_column_names_from_processed(
        args.processed_csv
    )

    num_np, cat_np, ord_np = decode_latents(
        latents,
        model,
        args.device,
        cat_cardinalities=cat_cardinalities,
        ord_cardinalities=ord_cardinalities,
        sample_cats=args.sample_cats,
        sample_ords=args.sample_ords,
        cat_temp=args.cat_temp,
        ord_temp=args.ord_temp,
        processed_csv=args.processed_csv,
        continuous_cols=continuous_cols,
        cat_cols=cat_cols_list,
        ord_cols=ord_cols_list,
    )
    if ord_np.shape[1] > 0 and not args.allow_unseen_ord:
        allowed_ord = infer_allowed_ord_values(args.processed_csv)
        for i, allowed in enumerate(allowed_ord):
            if i >= ord_np.shape[1]:
                break
            if not allowed:
                ord_np[:, i] = -1
                continue
            mask = ~np.isin(ord_np[:, i], list(allowed))
            ord_np[mask, i] = -1

    cont_cols, cat_cols, ord_cols = get_column_names_from_processed(args.processed_csv)
    columns = []
    parts = []

    if num_np.shape[1] > 0:
        use_cols = (
            cont_cols[: num_np.shape[1]]
            if cont_cols
            else [f"num_{i}" for i in range(num_np.shape[1])]
        )
        columns += use_cols
        parts.append(num_np[:, : len(use_cols)])
    if cat_np.shape[1] > 0:
        use_cols = (
            cat_cols[: cat_np.shape[1]]
            if cat_cols
            else [f"cat_{i}" for i in range(cat_np.shape[1])]
        )
        columns += use_cols
        parts.append(cat_np[:, : len(use_cols)])
    if ord_np.shape[1] > 0:
        use_cols = (
            ord_cols[: ord_np.shape[1]]
            if ord_cols
            else [f"ord_{i}" for i in range(ord_np.shape[1])]
        )
        columns += use_cols
        parts.append(ord_np[:, : len(use_cols)])

    data = np.concatenate(parts, axis=1) if parts else np.empty((latents.shape[0], 0))
    df = pd.DataFrame(data, columns=columns)

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f"Saved synthetic (encoded) data to {args.out_csv}")

    df = pd.read_csv(args.out_csv)
    print(len(df))

    df_reel = pd.read_csv(args.processed_csv)
    print(len(df_reel))


if __name__ == "__main__":
    main()
