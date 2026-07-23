"""scripts/diffusion/decode_latents_diffusion_cont.py

Decode latent vectors produced by the diffusion model back into continuous
synthetic tabular data using a trained MDN-VAE decoder (Bishop, 1994).

The numerical decoder is a Mixture Density Network (MDN): for each feature
the decoder predicts K mixing weights π_k, K means μ_k and K log-scales
log σ_k.  Sampling draws one component k ~ Categorical(π) then samples
x ~ N(μ_k, σ_k), which preserves the full conditional distribution rather
than collapsing to the Gaussian mean.

Pipeline:
    diffusion latents (.npy)
        → optional latent variance rescaling
        → MDN-VAE decoder  →  (gmm_pi_logits, gmm_mus, gmm_log_sigmas)
        → per-feature component sampling  k ~ Cat(π)
        → continuous sample  x ~ N(μ_k, σ_k)
        → calibrated missing-value masking
        → synthetic encoded CSV export

Module structure:
    1. _parse_int_list()              – parse CLI integer lists
    2. _cardinalities()               – infer category counts
    3. _allowed_values()              – infer valid ordinal values
    4. infer_schema_from_processed()  – infer dataset schema
    5. infer_allowed_ord_values()     – retrieve valid ordinal classes
    6. load_state_dict_safe()         – safe checkpoint loading
    7. get_column_names_from_processed()
                                      – recover dataset column names
    8. decode_latents()               – main latent decoding pipeline (MDN)
    9. _resolve_latents()             – resolve latent file path
    10. main()                        – CLI entry point
"""

import argparse
import os
from typing import List, Optional

import json
import numpy as np
import pandas as pd
import torch

from scripts.vae_continue.vae_tabular import TabVAE


# Default paths used when no CLI arguments are provided

DEFAULT_PARENT_DIR = "exp/diffusion_latent_test_run4"
DEFAULT_LATENT_DIR = "exp/diffusion_latent_test_run4/vae_latents_dataset"
DEFAULT_CHECKPOINT = "vae_test_run4_vae.pth"
DEFAULT_OUT_CSV = "exp/Face_BP/synth_diffusion_run4_encoded.csv"
DEFAULT_PROCESSED = "data/AllSZ_processed_test3.csv"


# 1. CLI utilities


def _parse_int_list(value: str) -> List[int]:
    """Convert a comma-separated string into a list of integers.

    Args:
        value (str): Raw CLI string.

    Returns:
        List[int]: Parsed integer list.
    """
    if value is None or value == "":
        return []

    return [int(x.strip()) for x in value.split(",") if x.strip()]


# 2. Cardinality inference


def _cardinalities(data: pd.DataFrame, cols):
    """Infer the cardinality of categorical or ordinal columns.

    Cardinality is defined as max(valid_values) + 1, assuming integer-coded
    columns starting at 0. Missing values (-1 or NaN) are excluded.

    Args:
        data (pd.DataFrame): Dataset rows without the metadata header row.
        cols (list[str]): Column names to process.

    Returns:
        list[int]: Cardinality for each column (0 if the column has no valid values).
    """
    cards = []

    for col in cols:
        vals = pd.to_numeric(data[col], errors="coerce")
        vals = vals.dropna().astype(int).values

        cards.append(int(vals.max()) + 1 if len(vals) > 0 else 0)

    return cards


# 3. Allowed ordinal values


def _allowed_values(data: pd.DataFrame, cols):
    """Retrieve all valid ordinal values for each ordinal column.

    Args:
        data (pd.DataFrame): Dataset without metadata row.
        cols (list[str]): Ordinal columns.

    Returns:
        list[set[int]]: Allowed values for each column.
    """
    allowed = []

    for col in cols:
        vals = pd.to_numeric(data[col], errors="coerce")
        vals = vals.dropna().astype(int)

        # Remove missing-value token
        vals = vals[vals != -1]

        allowed.append(set(vals.tolist()))

    return allowed


# 4. Dataset schema inference


def infer_schema_from_processed(csv_path: str):
    """Infer dataset schema from the processed CSV file.

    Args:
        csv_path (str): Path to processed dataset CSV.

    Returns:
        tuple:
            - number of numerical columns
            - categorical cardinalities
            - ordinal cardinalities
    """
    raw = pd.read_csv(csv_path, header=0, low_memory=False)

    metadata_row = raw.iloc[0].astype(str).str.lower().str.strip()
    metadata = pd.Series(metadata_row.values, index=raw.columns)

    # Actual dataset starts after metadata row
    data = raw.iloc[1:].copy()

    continuous_cols = metadata[metadata == "continue"].index.tolist()
    cat_cols = metadata[metadata == "cat"].index.tolist()
    ord_cols = metadata[metadata == "ord"].index.tolist()

    return (
        len(continuous_cols),
        _cardinalities(data, cat_cols),
        _cardinalities(data, ord_cols),
    )


# 5. Allowed ordinal class inference


def infer_allowed_ord_values(csv_path: str):
    """Infer all valid ordinal classes from the real dataset.
    Args:
        csv_path (str): Processed dataset CSV.

    Returns:
        list[set[int]]: Allowed ordinal values per column.
    """
    raw = pd.read_csv(csv_path, header=0, low_memory=False)

    metadata_row = raw.iloc[0].astype(str).str.lower().str.strip()
    metadata = pd.Series(metadata_row.values, index=raw.columns)

    data = raw.iloc[1:].copy()

    ord_cols = metadata[metadata == "ord"].index.tolist()

    return _allowed_values(data, ord_cols)


# 6. Safe checkpoint loading


def load_state_dict_safe(model: torch.nn.Module, state: dict) -> None:
    """Safely load a model checkpoint into a TabVAE instance.

    Args:
        model (torch.nn.Module): Target model.
        state (dict): Loaded checkpoint state_dict.
    """
    model_state = model.state_dict()

    filtered = {}

    # Keep only compatible tensors
    for key, value in state.items():
        if key in model_state and model_state[key].shape == value.shape:
            filtered[key] = value

    missing, unexpected = model.load_state_dict(filtered, strict=False)

    # Report architecture mismatches
    if missing or unexpected:
        print(
            f"[WARN] Checkpoint mismatch during loading. "
            f"Missing={missing}, unexpected={unexpected}"
        )


# 7. Recover dataset column names


def get_column_names_from_processed(csv_path: str):
    """Retrieve column names grouped by type from the preprocessed CSV.

    Reads the metadata row (row 0) to identify each column as continuous
    ("continue"), categorical ("cat"), or ordinal ("ord").

    Args:
        csv_path (str): Path to the preprocessed CSV file.

    Returns:
        tuple:
            continuous_cols (list[str]): Names of continuous columns.
            cat_cols (list[str])       : Names of categorical columns.
            ord_cols (list[str])       : Names of ordinal columns.
    """
    raw = pd.read_csv(csv_path, header=0, low_memory=False)

    metadata_row = raw.iloc[0].astype(str).str.lower().str.strip()
    metadata = pd.Series(metadata_row.values, index=raw.columns)

    continuous_cols = metadata[metadata == "continue"].index.tolist()
    cat_cols = metadata[metadata == "cat"].index.tolist()
    ord_cols = metadata[metadata == "ord"].index.tolist()

    return continuous_cols, cat_cols, ord_cols


# 8. Main latent decoding pipeline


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
    """Decode diffusion latents into continuous synthetic tabular data via MDN sampling.

    Runs the continuous TabVAE decoder on the latent matrix. For each patient
    and each feature, the GMM decoder outputs K mixing weights, K means, and K
    log-scales. One component is drawn from Categorical(π), then a value is
    sampled from the corresponding Gaussian (Bishop 1994). Numerical masks
    are calibrated per column to match the empirical presence rate from the
    real data. Categorical and ordinal columns (if present in the model) are
    decoded by argmax or temperature-scaled sampling.

    Args:
        latents (np.ndarray)       : Latent vectors of shape (N, z_dim).
        model (TabVAE)             : Trained continuous TabVAE decoder.
        device (torch.device)      : Device to run inference on.
        cat_cardinalities (list)   : Cardinalities for categorical columns.
        ord_cardinalities (list)   : Cardinalities for ordinal columns.
        sample_cats (bool)         : If True, sample categoricals; else argmax.
        sample_ords (bool)         : If True, sample ordinals; else expected value.
        cat_temp (float)           : Temperature for categorical sampling.
        ord_temp (float)           : Temperature for ordinal sampling.
        processed_csv (str | None) : Path to real CSV for presence-rate calibration.
        continuous_cols (list)     : Names of continuous columns.
        cat_cols (list)            : Names of categorical columns.
        ord_cols (list)            : Names of ordinal columns.

    Returns:
        tuple:
            num_np (np.ndarray) : Continuous values, shape (N, n_num); NaN for missing.
            cat_np (np.ndarray) : Integer category indices, shape (N, n_cat); -1 for missing.
            ord_np (np.ndarray) : Integer ordinal indices, shape (N, n_ord); -1 for missing.
    """

    # Evaluation mode disables dropout / training behaviour
    model.eval()

    # Disable gradient computation during inference
    with torch.no_grad():

        # Convert latent vectors into torch tensors
        z = torch.from_numpy(latents.astype(np.float32)).to(device)
        N = z.size(0)

        # Numerical mask placeholder (all observed — decoder uses it as context)
        mask_num = None
        if getattr(model, "n_num", 0) > 0:
            mask_num = torch.ones((N, model.n_num), device=device)

        # ── MDN-VAE decode ────────────────────────────────────────────────
        # Returns: num_mu (expected value), gmm_pi_logits, gmm_mus,
        #          gmm_log_sigmas, cat_logits, ord_logits,
        #          num_mask_logits, cat_mask_logits, ord_mask_logits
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

        # ── MDN sampling (Bishop 1994) ────────────────────────────────────
        # For each patient i and feature j:
        #   1. Draw component  k_{ij} ~ Categorical(softmax(π_{ij}))
        #   2. Sample          x_{ij} ~ N(μ_{ij,k}, σ_{ij,k})
        # This preserves the full conditional distribution; using num_mu
        # (the weighted mean) would collapse multimodal features.
        if gmm_mus.numel() > 0:
            K = gmm_mus.shape[-1]
            pi = torch.softmax(gmm_pi_logits, dim=-1)           # (N, n_num, K)
            # Flatten (N × n_num) for multinomial, then restore shape
            k_idx = torch.multinomial(
                pi.view(-1, K), num_samples=1
            ).view(N, gmm_mus.shape[1])                         # (N, n_num)
            k_exp    = k_idx.unsqueeze(-1)                       # (N, n_num, 1)
            mu_k     = gmm_mus.gather(-1, k_exp).squeeze(-1)    # (N, n_num)
            sigma_k  = torch.exp(gmm_log_sigmas).clamp(1e-4, 1e4).gather(
                -1, k_exp
            ).squeeze(-1)                                        # (N, n_num)
            num_np = (
                torch.distributions.Normal(mu_k, sigma_k).rsample().cpu().numpy()
            )
        else:
            num_np = np.empty((N, 0), dtype=np.float32)

        # Calibrated numerical masking

        if (
            num_mask_logits is not None
            and processed_csv is not None
            and continuous_cols is not None
        ):

            df_real = pd.read_csv(processed_csv, low_memory=False)

            # Skip metadata row
            df_data = df_real.iloc[1:]

            num_probs = torch.sigmoid(num_mask_logits)

            mask_num_np = np.ones(
                num_probs.cpu().numpy().shape,
                dtype=np.float32,
            )

            # Calibrate thresholds independently for each column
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

                # Quantile threshold matching empirical presence rate
                threshold = torch.quantile(
                    col_probs,
                    max(0.0, 1.0 - presence_rate),
                )

                mask_num_np[:, j] = (col_probs > threshold).float().cpu().numpy()

            num_np = num_np.copy()

            # Missing numerical values become NaN
            num_np[mask_num_np == 0] = np.nan

        # Fallback Bernoulli masking

        elif num_mask_logits is not None:

            mask_num_probs = torch.sigmoid(num_mask_logits)

            mask_num_np = (
                torch.bernoulli(mask_num_probs).cpu().numpy().astype(np.float32)
            )

            num_np = num_np.copy()

            num_np[mask_num_np < 0.5] = np.nan

        # Categorical reconstruction

        if cat_logits:

            # Probabilistic categorical sampling

            if sample_cats:

                cat_cols = []

                for logits in cat_logits:

                    probs = torch.softmax(
                        logits / cat_temp,
                        dim=1,
                    )

                    sampled = torch.multinomial(probs, num_samples=1).squeeze(1)

                    cat_cols.append(sampled)

                cat_np = torch.stack(cat_cols, dim=1).cpu().numpy()

            # Deterministic categorical decoding

            else:

                cat_np = (
                    torch.stack(
                        [torch.argmax(logits, dim=1) for logits in cat_logits],
                        dim=1,
                    )
                    .cpu()
                    .numpy()
                )

            # Convert reserved missing token back to -1
            if cat_cardinalities:

                for i, card in enumerate(cat_cardinalities):

                    if i >= cat_np.shape[1]:
                        break

                    cat_np[:, i] = np.where(
                        cat_np[:, i] == card,
                        -1,
                        cat_np[:, i],
                    )

            # Apply categorical missing-value masks

            if cat_mask_logits:

                cat_np = cat_np.copy()

                mask_logits = torch.cat(
                    [logit for logit in cat_mask_logits],
                    dim=1,
                )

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

        # Ordinal reconstruction

        if ord_logits:

            ord_cols = []

            for i, logits in enumerate(ord_logits):

                probs = torch.softmax(logits / ord_temp, dim=1)

                # Restrict to valid ordinal range
                if ord_cardinalities and i < len(ord_cardinalities):

                    card = ord_cardinalities[i]

                    valid_probs = probs[:, :card]

                    denom = valid_probs.sum(dim=1, keepdim=True).clamp_min(1e-8)

                    valid_probs = valid_probs / denom

                else:
                    valid_probs = probs

                # Probabilistic ordinal sampling

                if sample_ords:

                    sampled = torch.multinomial(valid_probs, num_samples=1).squeeze(1)

                    ord_cols.append(sampled)

                # Deterministic expected-value decoding

                else:

                    class_ids = torch.arange(
                        valid_probs.size(1), device=logits.device
                    ).float()

                    expected = (valid_probs * class_ids.unsqueeze(0)).sum(dim=1)

                    rounded = torch.round(expected).to(torch.int64)

                    if ord_cardinalities and i < len(ord_cardinalities):
                        rounded = torch.clamp(
                            rounded,
                            0,
                            ord_cardinalities[i] - 1,
                        )

                    ord_cols.append(rounded)

            ord_np = torch.stack(ord_cols, dim=1).cpu().numpy()

            # Apply ordinal missing-value masks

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
        default=True,
        help="Sample ordinal outputs from softmax instead of expected-value rounding (default: True)",
    )
    p.add_argument(
        "--cat_temp",
        type=float,
        default=None,
        help="Softmax temperature for categorical sampling (overrides best_diffusion_json)",
    )
    p.add_argument(
        "--ord_temp",
        type=float,
        default=None,
        help="Softmax temperature for ordinal sampling (overrides best_diffusion_json)",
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
        # CLI a priorité sur le JSON — ne remplacer que si non fourni explicitement
        if args.cat_temp is None and best_diff.get("cat_temp") is not None:
            args.cat_temp = float(best_diff["cat_temp"])
        if args.ord_temp is None and best_diff.get("ord_temp") is not None:
            args.ord_temp = float(best_diff["ord_temp"])

    # Défaut final si ni CLI ni JSON n'ont fourni de valeur
    if args.cat_temp is None:
        args.cat_temp = 1.5
    if args.ord_temp is None:
        args.ord_temp = 1.5

    latents_path = _resolve_latents(
        args.parent_dir, args.latent_dir, args.split, args.latents
    )
    latents = np.load(latents_path)

    current_std = latents.std()
    target_std = 1.0
    if current_std > target_std * 1.2:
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
            args.n_num = n_num
        if not cat_cardinalities:
            cat_cardinalities = []
        if not ord_cardinalities:
            ord_cardinalities = []
        print(
            f"[INFO] Using VAE config: n_num={args.n_num}, n_cat={len(cat_cardinalities)}, n_ord={len(ord_cardinalities)}"
        )

    if args.z_dim is None:
        args.z_dim = int(latents.shape[1])

    state = torch.load(args.checkpoint, map_location=args.device)
    inferred_hidden_dim = args.hidden_dim
    inferred_emb_dim = args.emb_dim
    inferred_k = 4  # default MDN components
    if "enc.0.weight" in state:
        inferred_hidden_dim = int(state["enc.0.weight"].shape[0])
    if "embs.0.weight" in state:
        inferred_emb_dim = int(state["embs.0.weight"].shape[1])
    elif "cat_token_proj.0.weight" in state:
        inferred_emb_dim = int(state["cat_token_proj.0.weight"].shape[1] - 1)
    # Infer K from the GMM pi head output dimension: shape = [n_num * K, hidden]
    if "dec_gmm_pi.2.weight" in state and args.n_num and args.n_num > 0:
        inferred_k = int(state["dec_gmm_pi.2.weight"].shape[0]) // args.n_num
    if inferred_hidden_dim != args.hidden_dim or inferred_emb_dim != args.emb_dim:
        print(
            f"[INFO] Inferred architecture from checkpoint: "
            f"hidden_dim={inferred_hidden_dim} (was {args.hidden_dim}), "
            f"emb_dim={inferred_emb_dim} (was {args.emb_dim}), "
            f"n_gmm_components={inferred_k}"
        )
    args.hidden_dim = inferred_hidden_dim
    args.emb_dim = inferred_emb_dim

    model = TabVAE(
        n_num=args.n_num,
        cat_cardinalities=cat_cardinalities,
        ord_cardinalities=ord_cardinalities,
        emb_dim=args.emb_dim,
        hidden_dim=args.hidden_dim,
        z_dim=args.z_dim,
        nhead=args.nhead,
        n_gmm_components=inferred_k,
    ).to(args.device)

    load_state_dict_safe(model, state)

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
