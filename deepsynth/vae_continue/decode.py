"""deepsynth/vae_continue/decode.py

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
    1. _cardinalities()               – infer category counts
    2. _allowed_values()              – infer valid ordinal values
    3. infer_schema_from_processed()  – infer dataset schema
    4. infer_allowed_ord_values()     – retrieve valid ordinal classes
    5. (strict checkpoint loading and sizes: deepsynth/utils/vae_rebuild.py)
    6. get_column_names_from_processed()
                                      – recover dataset column names
    7. decode_latents()               – main latent decoding pipeline (MDN)
    8. decode_continuous_latents()    – called by deepsynth/fusion/decode.py, in a fresh process
"""

import os

import numpy as np
import pandas as pd
import torch

from deepsynth.vae_continue.model import TabVAE, decode_with_predicted_pattern, real_presence
from deepsynth.utils.seeding import set_seed
from deepsynth.utils.vae_rebuild import check_latent_width, load_state_dict_checked, read_sizes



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

    A model trained with vae.continuous_training.missing_head_input: latent is decoded in the order of its training
    (vae_continue/model.py, decode_with_predicted_pattern): the missing cells are chosen first, from the latent, each
    column with its real share, then the values are decoded with that pattern. Any other model is decoded as before:
    with "nothing is missing" given to the decoder, then the calibrated mask.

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
        processed_csv (str | None) : Path to real CSV for presence-rate calibration (required with
                                     missing_head_input: latent).
        continuous_cols (list)     : Names of continuous columns.
        cat_cols (list)            : Names of categorical columns.
        ord_cols (list)            : Names of ordinal columns.

    Returns:
        tuple:
            num_np (np.ndarray) : Continuous values, shape (N, n_num); NaN for missing.
            cat_np (np.ndarray) : Integer category indices, shape (N, n_cat); -1 for missing.
            ord_np (np.ndarray) : Integer ordinal indices, shape (N, n_ord); -1 for missing.

    Raises:
        ValueError: If the model has missing_head_input "latent" and processed_csv or continuous_cols is not given.
    """
    predicted_pattern = getattr(model, "missing_head_input", "latent_and_pattern") == "latent"
    if predicted_pattern and (processed_csv is None or continuous_cols is None):
        raise ValueError("A continuous VAE with missing_head_input: latent needs processed_csv and continuous_cols: "
                         "each column keeps its real share of missing cells")

    # Evaluation mode disables dropout / training behaviour
    model.eval()

    # Disable gradient computation during inference
    with torch.no_grad():

        # Convert latent vectors into torch tensors
        z = torch.from_numpy(latents.astype(np.float32)).to(device)
        N = z.size(0)

        pattern = None
        if predicted_pattern:
            # missing_head_input: latent: the missing cells first, then the decoder with that pattern
            presence_rates = real_presence(processed_csv, continuous_cols).mean(axis=0)
            outputs, pattern = decode_with_predicted_pattern(model, z, presence_rates)
        else:
            # Numerical mask placeholder (all observed — decoder uses it as context)
            mask_num = None
            if getattr(model, "n_num", 0) > 0:
                mask_num = torch.ones((N, model.n_num), device=device)
            outputs = model.decode_from_latent(z, mask_num)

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
        ) = outputs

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

        # The pattern decoded with (missing_head_input: latent): its missing cells become NaN
        if pattern is not None:
            num_np = num_np.copy()
            num_np[pattern.cpu().numpy() == 0] = np.nan

        # Calibrated numerical masking

        elif (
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



def shrink_latents(latents: np.ndarray, std_max: float | None) -> tuple[np.ndarray, float | None]:
    """The rule decoding.cont_std_max: divide all latents by their std if it is above std_max.

    The std is one number over all patients and all dimensions together, so it also counts the differences
    between the dimensions' means, not only the spread within each dimension: latents with the right spread
    can still be shrunk (two dimensions of std 1 centred at +1 and -1 have a global std of 1.41). The values
    are scaled around 0, not around their mean. The limit (1.2 in the configs that reproduce earlier runs)
    has no recorded justification; null turns the rule off.

    Args:
        latents (np.ndarray): The continuous latents, shape (N, z_dim).
        std_max (float | None): decoding.cont_std_max; None = never shrink.

    Returns:
        tuple[np.ndarray, float | None]: The latents (unchanged if the rule did not fire), and the factor
            applied (None if it did not fire).
    """
    current_std = latents.std()                  # numpy scalar, as before the setting: identical arithmetic
    if std_max is None or not current_std > std_max:
        return latents, None
    factor = 1.0 / current_std
    return latents * factor, float(factor)


def describe_shrink(latents: np.ndarray, std_max: float | None, factor: float | None) -> str:
    """One log line saying whether decoding.cont_std_max fired, with the two spreads it could look at.

    Args:
        latents (np.ndarray): The latents before the rule, shape (N, z_dim).
        std_max (float | None): decoding.cont_std_max.
        factor (float | None): The factor applied by shrink_latents (None: not applied).

    Returns:
        str: The line (numbers only, about the latents, never about patients' values).
    """
    spreads = (f"global std {float(latents.std()):.4f}, "
               f"mean per-dimension std {float(latents.std(axis=0).mean()):.4f}")
    if std_max is None:
        return f"[INFO] Latent rescaling off (decoding.cont_std_max: null); {spreads}"
    if factor is None:
        return f"[INFO] Latent rescaling did not fire ({spreads}; limit {std_max:g})"
    return f"[INFO] Latent rescaling fired: all latents x {factor:.4f} ({spreads}; limit {std_max:g})"


def decode_continuous_latents(
    *,
    latents: str,
    checkpoint: str,
    processed_csv: str,
    out_csv: str,
    sample_cats: bool,
    cat_temp: float,
    ord_temp: float,
    seed: int,
    cont_std_max: float | None,
) -> None:
    """Decode continuous latents (e.g. generated by the diffusion model) to a CSV.

    Kept exactly as the original command line behaved:
      - ordinal outputs are always sampled (the old --sample_ords flag defaulted to True);
      - latents whose global std is above decoding.cont_std_max are rescaled to std 1 before decoding
        (see shrink_latents; null = never);
      - the device is cuda if available, else cpu.

    Args:
        latents (str): The .npy latents to decode, shape (N, z_dim).
        checkpoint (str): The VAE .pth checkpoint.
        processed_csv (str): Processed CSV (column layout and cardinalities).
        out_csv (str): CSV to write (no type row).
        sample_cats (bool): Draw categories from the softmax instead of argmax.
        cat_temp (float): Softmax temperature for categorical sampling.
        ord_temp (float): Softmax temperature for ordinal sampling.
        seed (int): Random seed of the sampling.
        cont_std_max (float | None): decoding.cont_std_max (None = no rescaling).
    """
    sample_ords = True
    allow_unseen_ord = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(seed)

    latents_path = latents
    latents = np.load(latents_path)

    shrunk, factor = shrink_latents(latents, cont_std_max)
    print(describe_shrink(latents, cont_std_max, factor))
    latents = shrunk

    # The model has only continuous inputs: no categorical or ordinal heads.
    n_num, cat_inferred, ord_inferred = infer_schema_from_processed(processed_csv)
    cat_cardinalities = []
    ord_cardinalities = []
    print(
        f"[INFO] Using VAE config: n_num={n_num}, n_cat={len(cat_cardinalities)}, n_ord={len(ord_cardinalities)}"
    )

    # Rebuild the empty network with the sizes stored in the weights file, then fill it.
    # The sizes (hidden_dim, z_dim, number of mixture components) are NOT taken from the config
    # or from a JSON file: the config only lists candidates and the search picked one, whereas
    # every saved matrix keeps the shape it was trained with. See deepsynth/utils/vae_rebuild.py.
    # Loading is strict: a mismatch stops the run.
    state = torch.load(checkpoint, map_location=device)
    sizes = read_sizes(state, n_num=n_num)
    check_latent_width(latents, sizes["z_dim"], checkpoint)
    print(f"[INFO] VAE sizes read from the checkpoint: {sizes}")

    model = TabVAE(
        n_num=n_num,
        cat_cardinalities=cat_cardinalities,
        ord_cardinalities=ord_cardinalities,
        **sizes,
    ).to(device)

    load_state_dict_checked(model, state)

    continuous_cols, cat_cols_list, ord_cols_list = get_column_names_from_processed(
        processed_csv
    )

    num_np, cat_np, ord_np = decode_latents(
        latents,
        model,
        device,
        cat_cardinalities=cat_cardinalities,
        ord_cardinalities=ord_cardinalities,
        sample_cats=sample_cats,
        sample_ords=sample_ords,
        cat_temp=cat_temp,
        ord_temp=ord_temp,
        processed_csv=processed_csv,
        continuous_cols=continuous_cols,
        cat_cols=cat_cols_list,
        ord_cols=ord_cols_list,
    )
    if ord_np.shape[1] > 0 and not allow_unseen_ord:
        allowed_ord = infer_allowed_ord_values(processed_csv)
        for i, allowed in enumerate(allowed_ord):
            if i >= ord_np.shape[1]:
                break
            if not allowed:
                ord_np[:, i] = -1
                continue
            mask = ~np.isin(ord_np[:, i], list(allowed))
            ord_np[mask, i] = -1

    cont_cols, cat_cols, ord_cols = get_column_names_from_processed(processed_csv)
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

    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"Saved synthetic (encoded) data to {out_csv}")

    df = pd.read_csv(out_csv)
    print(len(df))

    df_reel = pd.read_csv(processed_csv)
    print(len(df_reel))
