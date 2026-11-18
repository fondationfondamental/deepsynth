"""deepsynth/vae_cat/reconstruct.py

Decode latent vectors back to tabular data using a trained cat/ord TabVAE.

Reads a .npy latent file produced by the training step (train.py), passes the vectors
through the trained TabVAE decoder, and writes a CSV with the same
column order and type-metadata row as the original processed CSV.

Pipeline:
    .pth checkpoint + .npy latents + processed CSV
        → infer architecture from checkpoint
        → TabVAE.decode_from_latent()
        → post-process predictions (argmax for cat/ord, stochastic mask → -1)
        → output CSV  (metadata row + data rows)

Module structure:
    1. load_metadata_and_cardinalities() – parse column types and cardinalities
    2. (strict checkpoint loading and sizes: deepsynth/utils/vae_rebuild.py)
    3. decode_latents()                  – full decoding pipeline
    4. check_categorical_vae()           – the step (cfg, experiment); can run alone
"""

import os
import json
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch

from deepsynth.vae_cat.model import TabVAE

# ---------------------------------------------------------------------------
# 1. Metadata and cardinality extraction
# ---------------------------------------------------------------------------


from deepsynth.utils.seeding import set_seed
from deepsynth.config import Config, as_dict
from deepsynth.experiment import Experiment, run_from_command_line
from deepsynth.utils.vae_runs import checkpoint_of, select_best_run
from deepsynth.utils.vae_rebuild import check_latent_width, load_state_dict_checked, read_sizes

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
# 3. Core decoding pipeline
# ---------------------------------------------------------------------------


class CheckPicking(NamedTuple):
    """How to pick the categorical and ordinal values when decoding.checks_draw is true: as the final table.

    Attributes:
        sample_cats (bool): Draw the categories (False: the most probable one, the missing class excluded).
        sample_ords (bool): Draw the ordinal levels (False: the rounded expected level).
        cat_temp (float): Temperature of the categories.
        ord_temp (float): Temperature of the ordinal levels.
    """
    sample_cats: bool
    sample_ords: bool
    cat_temp: float
    ord_temp: float


def _pick_categories(logits: torch.Tensor, missing_token: int, picking: CheckPicking | None) -> np.ndarray:
    """The category of each row, from the decoder's scores of one categorical column.

    Args:
        logits (torch.Tensor): The scores, (rows, categories + 1); the last class is "missing".
        missing_token (int): The index of the "missing" class.
        picking (CheckPicking | None): None: the most probable class, "missing" included (then -1).
            Otherwise the rule of the final table (deepsynth/vae_cat/decode.py): "missing" excluded,
            drawn at cat_temp if sample_cats, else the most probable.

    Returns:
        np.ndarray: One code per row (-1 = missing).
    """
    if picking is None:
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        preds[preds == missing_token] = -1
        return preds
    logits_valid = logits.clone()
    logits_valid[:, missing_token] = -1e9          # the "missing" class cannot be picked
    if picking.sample_cats:
        probs = torch.softmax(logits_valid / picking.cat_temp, dim=1)
        return torch.multinomial(probs, num_samples=1).squeeze(1).cpu().numpy()
    return torch.argmax(logits_valid, dim=1).cpu().numpy()


def _pick_levels(logits: torch.Tensor, missing_token: int, picking: CheckPicking | None) -> np.ndarray:
    """The level of each row, from the decoder's scores of one ordinal column.

    Args:
        logits (torch.Tensor): The scores, (rows, levels + 1); the last class is "missing".
        missing_token (int): The index of the "missing" class.
        picking (CheckPicking | None): None: the most probable class, "missing" included (then -1).
            Otherwise the rule of the final table (deepsynth/vae_cat/decode.py): "missing" excluded,
            drawn at ord_temp if sample_ords, else the rounded expected level.

    Returns:
        np.ndarray: One level per row (-1 = missing).
    """
    if picking is None:
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        preds[preds == missing_token] = -1
        return preds
    logits_valid = logits[:, :missing_token]        # only the real levels
    probs = torch.softmax(logits_valid / picking.ord_temp, dim=1)
    if picking.sample_ords:
        return torch.multinomial(probs, num_samples=1).squeeze(1).cpu().numpy()
    levels = torch.arange(logits_valid.size(1), device=logits.device).float()
    preds = torch.round((probs * levels).sum(dim=1)).long().cpu().numpy()
    return np.clip(preds, 0, missing_token - 1)


def decode_latents(
    checkpoint_path,
    latents_path,
    processed_path,
    output_csv,
    train_config_path,
    device=None,
    picking: CheckPicking | None = None,
):
    """Decode a .npy latents file back to a tabular CSV using a trained TabVAE.

    Steps:
        1. Load column configuration from exp/vae/train_config.json.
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
        device (str | None)   : Torch device; auto-detected when None.
        picking (CheckPicking | None): How to pick the categorical and ordinal values: None, the most
            probable class; otherwise the rule of the final table (decoding.checks_draw).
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

    # Step 4: rebuild the empty network with the sizes stored in the weights file, then fill it.
    # The sizes (hidden_dim, z_dim, emb_dim) are NOT taken from the config: the config only lists
    # candidates and the search picked one, whereas every saved matrix keeps the shape it was
    # trained with. See deepsynth/utils/vae_rebuild.py. Loading is strict: a mismatch stops the run.
    print(f"[DEBUG] Loading checkpoint from: {checkpoint_path}")
    state = torch.load(checkpoint_path, map_location=device)
    sizes = read_sizes(state)
    check_latent_width(latents, sizes["z_dim"], checkpoint_path)
    model = TabVAE(
        n_num=len(continuous_cols),
        cat_cardinalities=cat_cardinalities,
        ord_cardinalities=ord_cardinalities,
        **sizes,
    ).to(device)

    print(f"[DEBUG] Model type: {type(model)}")
    print(f"[DEBUG] Model class: {model.__class__}")
    print(f"[DEBUG] Model params: {sum(p.numel() for p in model.parameters())}")
    print(f"[DEBUG] Checkpoint keys: {len(state)}")

    load_state_dict_checked(model, state)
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
        preds = _pick_categories(logits, cat_cardinalities[i], picking)
        preds[cat_mask[:, i] == 0] = -1
        cat_np.append(preds)

    cat_np = (
        np.stack(cat_np, axis=1)
        if cat_np
        else np.empty((z.shape[0], 0), dtype=np.int64)
    )

    ord_np = []
    for i, logits in enumerate(ord_logits):
        preds = _pick_levels(logits, ord_cardinalities[i], picking)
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


def check_categorical_vae(cfg: Config, experiment: Experiment) -> None:
    """Check that the trained categorical/ordinal VAE can rebuild the real data: decode its latents to a CSV.

    The VAE run used is the one every later step uses: the best score among the runs whose
    beta converged (select_best_run on its run_metrics.csv).

    The categorical and ordinal values are the most probable ones, or, with decoding.checks_draw, picked
    with the decoding settings of the config, as in the final table (SCIENCE_NOTES.md §25).

    Args:
        cfg (Config): The run config (decoding).
        experiment (Experiment): The experiment folder (reads the trained runs, writes the rebuilt data).

    Raises:
        FileNotFoundError: If the checkpoint, the latents or the processed dataset is missing.
    """
    metrics_csv = experiment.vae_cat_metrics
    model_dir = experiment.vae_cat_models
    processed = experiment.dataset_csv
    output = experiment.vae_cat_reconstructed
    train_config = experiment.vae_cat_train_config
    dec = cfg.decoding
    seed = dec.seed
    picking = CheckPicking(dec.sample_cats, dec.sample_ords, dec.cat_temp, dec.ord_temp) if dec.checks_draw else None
    set_seed(seed)

    run_id, latents_file = select_best_run(metrics_csv)
    print(f"Selected VAE run: {run_id}")
    checkpoint = checkpoint_of(run_id, model_dir)
    latents = latents_file

    for path in (checkpoint, latents, processed):
        if not os.path.exists(path):
            raise FileNotFoundError(path)

    decode_latents(
        checkpoint_path=checkpoint,
        latents_path=latents,
        processed_path=processed,
        output_csv=output,
        train_config_path=train_config,
        device=None,
        picking=picking,
    )


if __name__ == "__main__":
    run_from_command_line(check_categorical_vae)
