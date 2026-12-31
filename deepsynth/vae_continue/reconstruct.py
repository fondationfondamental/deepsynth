"""deepsynth/vae_continue/reconstruct.py

Decode latent vectors back to tabular data using the trained continuous TabVAE.

Reads a .npy latent file produced by the training step (train.py), passes the vectors through
the trained TabVAE GMM decoder, samples one value per feature from the selected
Gaussian component, and writes a CSV with the same column order and type-metadata
row as the original processed CSV.

Numeric missing values are determined by a calibrated threshold strategy:
for each column the empirical presence rate from the real dataset is used to
set a quantile threshold on the predicted mask probabilities, preserving
the real missing-value rate in the synthetic output.

A model trained with vae.continuous_training.missing_head_input: latent is decoded in the order of its training
(model.py, decode_with_predicted_pattern): the missing cells are chosen first, from the latent, each column with its
real share, then the values are decoded with that pattern.

Pipeline:
    .pth checkpoint + .npy latents + processed CSV
        → infer architecture from checkpoint
        → TabVAE.decode_from_latent()  (returns GMM parameters)
        → sample one GMM component per patient per feature
        → calibrated missing-value mask  →  NaN
        → output CSV  (metadata row + data rows)

Module structure:
    1. load_metadata_and_cardinalities() – parse column types from the processed CSV
    2. (strict checkpoint loading and sizes: deepsynth/utils/vae_rebuild.py)
    3. decode_latents()                  – full decoding pipeline
    4. print_own_correlation()           – per column, how well each patient is rebuilt from their own latent
    5. check_continuous_vae()            – the step (cfg, experiment); can run alone
"""

import os
import json
import numpy as np
import pandas as pd
import torch

from deepsynth.vae_continue.model import (TabVAE, decode_with_predicted_pattern, real_continuous_values,
                                          real_presence)
from deepsynth.vae_continue.own_correlation import format_own_correlation, own_correlation_table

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
# 3. Core decoding pipeline
# ---------------------------------------------------------------------------


def decode_latents(
    checkpoint_path,
    latents_path,
    processed_path,
    output_csv,
    train_config_path,
    device=None,
):
    """Decode a .npy latents file back to a tabular CSV using a trained TabVAE.

    Steps:
        1. Load column configuration from exp/vae_continue/train_config.json.
        2. Parse the processed CSV to recover cardinalities and metadata.
        3. Load the latent vectors from the .npy file.
        4. Read the model sizes (hidden_dim, z_dim, mixture components) from the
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

    # Step 4: rebuild the empty network with the sizes stored in the weights file, then fill it.
    # The sizes (hidden_dim, z_dim, emb_dim) are NOT taken from the config: the config only lists
    # candidates and the search picked one, whereas every saved matrix keeps the shape it was
    # trained with. See deepsynth/utils/vae_rebuild.py. Loading is strict: a mismatch stops the run.
    # The number of mixture components is read the same way (width of the mixture head / columns).
    state = torch.load(checkpoint_path, map_location=device)
    sizes = read_sizes(state, n_num=len(continuous_cols))
    check_latent_width(latents, sizes["z_dim"], checkpoint_path)
    model = TabVAE(n_num=len(continuous_cols), **sizes).to(device)

    load_state_dict_checked(model, state)
    model.eval()

    # Step 5: decode latent vectors
    z = torch.from_numpy(latents.astype(np.float32)).to(device)
    if model.missing_head_input == "latent":
        # the missing cells first, then the decoder with that pattern; the values are drawn in step 6
        presence_rates = real_presence(processed_path, continuous_cols).mean(axis=0)
        with torch.no_grad():
            outputs, pattern = decode_with_predicted_pattern(model, z, presence_rates)
        _, gmm_pi_logits, gmm_mus, gmm_log_sigmas, cat_logits, ord_logits, *_ = outputs
        num_mask = pattern.cpu().numpy()
        cat_mask = np.ones((z.shape[0], 0), dtype=np.float32)
        ord_mask = np.ones((z.shape[0], 0), dtype=np.float32)
    else:
        gmm_pi_logits, gmm_mus, gmm_log_sigmas, cat_logits, ord_logits, num_mask, cat_mask, ord_mask = (
            _decode_with_calibrated_mask(model, z, processed_path, continuous_cols, cat_cols, ord_cols, device))
    return _write_decoded(gmm_pi_logits, gmm_mus, gmm_log_sigmas, cat_logits, ord_logits, num_mask, cat_mask,
                          ord_mask, z, continuous_cols, cat_cols, ord_cols, cat_cardinalities, ord_cardinalities,
                          meta_row, output_csv)


def _decode_with_calibrated_mask(model, z, processed_path, continuous_cols, cat_cols, ord_cols, device):
    """Decode as before missing_head_input existed: "nothing is missing" given to the decoder, then a calibrated mask.

    Args:
        model (TabVAE): The continuous VAE (missing_head_input latent_and_pattern).
        z (torch.Tensor): Latent vectors (N, z_dim).
        processed_path (str): The processed dataset (presence rates).
        continuous_cols (list): Continuous columns of the VAE.
        cat_cols (list): Categorical columns (none in this VAE).
        ord_cols (list): Ordinal columns (none in this VAE).
        device (str): Torch device.

    Returns:
        tuple: gmm_pi_logits, gmm_mus, gmm_log_sigmas, cat_logits, ord_logits, num_mask, cat_mask, ord_mask.
    """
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

        # How the missing-value masks are generated
        mask_strategy = "calibrated"  # "bernoulli", "probabilistic" or "calibrated"

        if mask_strategy == "calibrated":
            df_real = pd.read_csv(processed_path, low_memory=False)
            df_data = df_real.iloc[1:]  # Skip metadata row

            num_probs = torch.sigmoid(num_mask_logits)  # (N, n_num)
            cat_probs_list = [torch.sigmoid(l) for l in cat_mask_logits]
            ord_probs_list = [torch.sigmoid(l) for l in ord_mask_logits]

            # --- Numeric ---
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

            # --- Categorical ---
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
            # Option A: the probabilities themselves (softer, not forced to 0/1)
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
            # Standard Bernoulli draw (forced to 0/1, variable rate)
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
    return gmm_pi_logits, gmm_mus, gmm_log_sigmas, cat_logits, ord_logits, num_mask, cat_mask, ord_mask


def _write_decoded(gmm_pi_logits, gmm_mus, gmm_log_sigmas, cat_logits, ord_logits, num_mask, cat_mask, ord_mask, z,
                   continuous_cols, cat_cols, ord_cols, cat_cardinalities, ord_cardinalities, meta_row, output_csv):
    """Draw the values, leave the masked cells missing, and write the decoded CSV (type row first).

    Args:
        gmm_pi_logits, gmm_mus, gmm_log_sigmas (torch.Tensor): The mixture of each cell (N, n_num, K).
        cat_logits, ord_logits (list): Categorical and ordinal heads (empty in this VAE).
        num_mask, cat_mask, ord_mask (np.ndarray): 1 = observed, 0 = missing.
        z (torch.Tensor): The latent vectors (for the number of rows).
        continuous_cols, cat_cols, ord_cols (list): The columns, in order.
        cat_cardinalities, ord_cardinalities (list): Cardinalities (their last code is the missing token).
        meta_row (pd.Series): The type of each column.
        output_csv (str): The CSV to write.
    """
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


def print_own_correlation(checkpoint_path, latents_path, processed_path, train_config_path, seed):
    """Print how well each column of each real patient is rebuilt from the patient's own latent.

    One line per column (own_correlation.py): names and correlations only. The global random state is restored
    after the model is rebuilt, and the draws use their own generator, so nothing later in the run changes.

    Args:
        checkpoint_path (str): The .pth model checkpoint.
        latents_path (str): The .npy latents of the real patients (row i = patient i of the processed dataset).
        processed_path (str): The processed dataset (row 0 = types).
        train_config_path (str): train_config.json of the training (the continuous columns, in order).
        seed (int): Seed of the draws.
    """
    with open(train_config_path) as f:
        continuous_cols = json.load(f)["continuous_cols"]
    latents = np.load(latents_path)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    sizes = read_sizes(state, n_num=len(continuous_cols))
    check_latent_width(latents, sizes["z_dim"], checkpoint_path)
    with torch.random.fork_rng():                       # building the layers draws their starting weights
        model = TabVAE(n_num=len(continuous_cols), **sizes)
    load_state_dict_checked(model, state)
    real = real_continuous_values(processed_path, continuous_cols)
    print(format_own_correlation(own_correlation_table(model, latents, real, seed)))


def check_continuous_vae(cfg: Config, experiment: Experiment) -> None:
    """Check that the trained continuous VAE can rebuild the real data: decode its latents to a CSV.

    The VAE run used is the one every later step uses: the best score among the runs whose
    beta converged (select_best_run on its run_metrics.csv). Then print, per column, how well each
    real patient's value is rebuilt from the patient's own latent (print_own_correlation).

    Args:
        cfg (Config): The run config (decoding.seed).
        experiment (Experiment): The experiment folder (reads the trained runs, writes the rebuilt data).

    Raises:
        FileNotFoundError: If the checkpoint, the latents or the processed dataset is missing.
    """
    metrics_csv = experiment.vae_cont_metrics
    model_dir = experiment.vae_cont_models
    processed = experiment.dataset_csv
    output = experiment.vae_cont_reconstructed
    train_config = experiment.vae_cont_train_config
    seed = cfg.decoding.seed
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
    )
    print_own_correlation(checkpoint, latents, processed, train_config, seed)


if __name__ == "__main__":
    run_from_command_line(check_continuous_vae)
