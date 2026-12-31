"""deepsynth/vae_continue/model.py

VAE for continuous/numeric tabular data with missing-value support and a
Mixture Density Network (MDN) decoder.

Encodes each patient's numeric features into a continuous latent vector z
using a TransformerBlock encoder (two-layer, single-token), then decodes via a
per-feature Gaussian Mixture Model (GMM, K=4 components, Bishop 1994).
Categorical and ordinal features are not handled here; see vae_cat.

Pipeline:
    processed CSV  →  TabularDataset
                   →  TabVAE (encode → reparameterize → decode)
                   →  train_vae() with adaptive β via PI controller
                   →  encode_dataset_and_save() → latents.npy

Module structure:
    1. TransformerBlock         – two-layer self-attention encoder block
    2. TabularDataset           – PyTorch Dataset wrapping numeric arrays
    3. TabVAE                   – full VAE model (encode / reparameterize / decode)
    4. Loss functions           – ssim_correlation_loss_cont(), vae_loss()
    5. Training pipeline        – train_vae()
    6. Inference helper         – encode_dataset_and_save()
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from torch.distributions import Normal, MultivariateNormal

from deepsynth.utils import output
from deepsynth.utils.training_config import MISSING_HEAD_INPUTS, RECONSTRUCTION_AVERAGES

# ---------------------------------------------------------------------------
# 1. Transformer encoder
# ---------------------------------------------------------------------------


class TransformerBlock(nn.Module):
    """Transformer encoder block used inside TabVAE.

    Args:
        d_model (int): Dimension of the model.
        nhead (int): Number of parallel attention heads.
        num_layers (int): Number of transformer layers.
        dropout (float): Dropout probability applied inside each layer.
    """

    def __init__(self, d_model=128, nhead=8, num_layers=2, dropout=0.1):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers)

    def forward(self, x):
        """Pass x through the transformer encoder stack.

        Args:
            x (torch.Tensor): Input of shape (B, seq_len, d_model).

        Returns:
            torch.Tensor: Encoded output of the same shape.
        """
        return self.encoder(x)


# ---------------------------------------------------------------------------
# 2. Dataset
# ---------------------------------------------------------------------------


class TabularDataset(Dataset):
    """PyTorch Dataset wrapping numeric arrays.

    Missing values are encoded as NaN → 0, presence tracked by a float32 mask.

    Args:
        X_num (np.ndarray | None): Float32 array of shape (N, n_num).
        X_cat: Ignored (kept for API compatibility).
        X_ord: Ignored (kept for API compatibility).
    """

    def __init__(self, X_num, X_cat=None, X_ord=None):
        self.mask_num = None
        self.X_num = None

        if X_num is not None:
            self.mask_num = (~np.isnan(X_num)).astype(np.float32)
            X_num = np.nan_to_num(X_num, nan=0.0)
            self.X_num = X_num.astype(np.float32)

    def __len__(self):
        """Return the number of rows in the dataset.

        Returns:
            int: Number of samples.

        Raises:
            ValueError: If X_num is None.
        """

        if self.X_num is not None:
            return self.X_num.shape[0]

        raise ValueError("Empty Dataset")

    def __getitem__(self, idx):
        """Return one sample as a 6-tuple of tensors.

        Returns:
            tuple: (num, cat, ord, mask_num, mask_cat, mask_ord)
                cat, ord, mask_cat and mask_ord are always empty tensors.
        """

        num = (
            torch.from_numpy(self.X_num[idx])
            if self.X_num is not None
            else torch.empty(0)
        )

        mask_num = (
            torch.from_numpy(self.mask_num[idx])
            if self.mask_num is not None
            else torch.empty(0)
        )

        cat = torch.empty(0, dtype=torch.int64)
        ord_ = torch.empty(0, dtype=torch.int64)
        mask_cat = torch.empty(0)
        mask_ord = torch.empty(0)

        return num, cat, ord_, mask_num, mask_cat, mask_ord


# ---------------------------------------------------------------------------
# 3. Model: TabVAE
# ---------------------------------------------------------------------------


class TabVAE(nn.Module):
    """Variational Autoencoder for continuous tabular data.

    Architecture Overview:

    Encoder
    -------
    The values and the presence mask of all numeric features are concatenated
    (2 × n_num inputs), passed through two FC layers, then through a
    TransformerBlock (2 layers, 1 head, one item per patient: each patient
    attends only to itself). The result is projected to μ and log σ² via two
    separate linear heads. The layer num_token (Linear(2, hidden_dim)) is
    built but not used: it stays so that saved checkpoints keep loading.

    Decoder
    -------
    z (sampled from q(z|x)) is concatenated with the numeric presence mask
    and passed through two FC layers.  Output heads reconstruct:
      - Numeric  : GMM per feature (mixture of Gaussians)
      - Mask     : Binary logits predicting which values were observed

    Args:
        n_num (int): Number of numeric features.
        hidden_dim (int): Width of FC layers and ResidualMLP dimension.
        z_dim (int): Dimensionality of the latent space.
        n_gmm_components (int): Number of GMM components per numeric feature.
        missing_head_input (str): vae.continuous_training.missing_head_input.
        min_component_std (float): vae.continuous_training.min_component_std: the smallest width of a mixture
            component, in normal scores (0 = no minimum, as before the setting).

    Raises:
        ValueError: If missing_head_input is unknown, or min_component_std is not a finite number >= 0.
    """

    def __init__(
        self,
        n_num,
        cat_cardinalities=None,
        ord_cardinalities=None,
        *,
        hidden_dim,
        z_dim,
        n_gmm_components,
        missing_head_input="latent_and_pattern",
        min_component_std=0.0,
    ):
        super().__init__()
        if missing_head_input not in MISSING_HEAD_INPUTS:
            raise ValueError(f"missing_head_input: expected one of {MISSING_HEAD_INPUTS}, got {missing_head_input!r}")
        if isinstance(min_component_std, bool) or not np.isfinite(min_component_std) or min_component_std < 0:
            raise ValueError(f"min_component_std: expected a finite number >= 0, got {min_component_std!r}")
        self.n_num = n_num
        self.K = n_gmm_components
        self.missing_head_input = missing_head_input   # vae.continuous_training.missing_head_input

        # Not used by encode(): kept because every saved checkpoint holds its weights, and the loading refuses a
        # checkpoint with layers the model lacks (utils/vae_rebuild.load_state_dict_checked)
        self.num_token = nn.Linear(2, hidden_dim)

        # Encoder: flat concat → FC → Transformer → μ / logvar
        enc_in = n_num * 2  # value + mask

        self.enc = nn.Sequential(
            nn.Linear(enc_in, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # encode() feeds this block ONE item per patient (unsqueeze(1)): an item can only
        # attend to itself, so the result cannot depend on the number of heads. 1 head.
        self.transformer = TransformerBlock(
            d_model=hidden_dim, nhead=1, num_layers=2
        )

        self.fc_mu = nn.Linear(hidden_dim, z_dim)
        self.fc_logvar = nn.Linear(hidden_dim, z_dim)

        # Decoder: z + mask_num → FC → output heads
        dec_in = z_dim + self.n_num
        self.dec_fc = nn.Sequential(
            nn.Linear(dec_in, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # GMM reconstruction heads — each outputs (B, n_num * K), reshaped to (B, n_num, K)
        self.dec_gmm_pi = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, n_num * n_gmm_components)
        )
        self.dec_gmm_mu = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, n_num * n_gmm_components)
        )
        self.dec_gmm_logsigma = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, n_num * n_gmm_components)
        )

        # Linear mixing layer for numeric features (init = identity).
        if n_num > 0:
            self.corr_mix = nn.Linear(n_num, n_num, bias=False)
            nn.init.eye_(self.corr_mix.weight)
        else:
            self.corr_mix = None

        # Missing-value mask prediction heads (one logit per feature). latent_and_pattern: from the decoder state,
        # which holds the pattern given to the decoder, so the head can copy it. latent: from the latent only.
        # The layer names differ, so the saved weights tell which one a model has (utils/vae_rebuild.read_sizes).
        if missing_head_input == "latent":
            self.dec_mask_latent = nn.Sequential(nn.Linear(z_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, n_num))
        else:
            self.dec_mask_num = nn.Sequential(nn.ReLU(), nn.Linear(hidden_dim, n_num))

        # Smallest width of a mixture component (vae.continuous_training.min_component_std). Above 0 it is saved
        # with the weights, so a rebuilt model gets the same one (utils/vae_rebuild.read_sizes); at 0 nothing is
        # added and the saved weights are those of a model made before the setting.
        self.min_component_std = float(min_component_std)
        if self.min_component_std > 0:
            self.register_buffer("saved_min_component_std", torch.tensor(self.min_component_std))

    # Encoder
    def encode(self, x_num, x_cat=None, x_ord=None, mask_num=None, mask_cat=None, mask_ord=None):
        """Encode numeric inputs to latent distribution parameters (μ, logvar).

        Args:
            x_num (torch.Tensor): Numeric values (B, n_num).
            mask_num (torch.Tensor): Numeric presence mask (B, n_num).
            x_cat, x_ord, mask_cat, mask_ord: Ignored (kept for API compatibility).

        Returns:
            tuple[torch.Tensor, torch.Tensor]:
                - mu     : Mean of the approximate posterior q(z|x) (B, z_dim).
                - logvar : Log-variance of q(z|x) (B, z_dim).
        """
        parts = []

        if self.n_num > 0:
            parts.append(x_num)
            parts.append(mask_num)

        x = torch.cat(parts, dim=1)
        h = self.enc(x)
        h = h.unsqueeze(1)
        h = self.transformer(h)
        h = h.squeeze(1)
        return self.fc_mu(h), self.fc_logvar(h)

    # Reparameterization
    def reparameterize(self, mu, logvar):
        """Reparameterization trick.

        Mathematical Operation:
            z = μ + sigma x ε
            where ε ~ N(0,1) and sigma = exp(0.5 x logvar)
        Args:
            mu (torch.Tensor): Mean (B, z_dim).
            logvar (torch.Tensor): Log-variance (B, z_dim).

        Returns:
            torch.Tensor: Sampled latent vector z (B, z_dim).
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def kld_with_structured_prior(self, mu, logvar, prior_mu, prior_L):
        """KLD between q(z|x) and a structured prior p(z).

        Computes KL(q(z|x) || p(z)) where:
        - q(z|x) = N(mu, diag(exp(logvar))) [diagonal Gaussian posterior]
        - p(z) = N(prior_mu, L @ L.T) [multivariate Gaussian prior with correlation]

        Args:
            mu (torch.Tensor): Posterior mean (B, z_dim).
            logvar (torch.Tensor): Posterior log-variance (B, z_dim).
            prior_mu (torch.Tensor): Prior mean (z_dim,).
            prior_L (torch.Tensor): Cholesky decomposition of prior covariance (z_dim, z_dim).

        Returns:
            torch.Tensor: KLD scalar.
        """
        z = self.reparameterize(mu, logvar)

        std = torch.exp(0.5 * logvar)
        log_q = Normal(mu, std).log_prob(z).sum(-1)

        dist_p = MultivariateNormal(prior_mu, scale_tril=prior_L)
        log_p = dist_p.log_prob(z)

        return (log_q - log_p).mean()

    # Decoder helpers
    def _prepare_dec_input(self, z, mask_num):
        """Concatenate z with the numeric presence mask before decoding.

        Args:
            z (torch.Tensor): Latent vectors (B, z_dim).
            mask_num (torch.Tensor | None): Numeric mask (B, n_num).

        Returns:
            torch.Tensor: Decoder input (B, z_dim + n_num).
        """
        parts = [z]

        if self.n_num > 0:
            if mask_num is None:
                mask_num = torch.zeros((z.size(0), self.n_num), device=z.device)
            parts.append(mask_num)

        return torch.cat(parts, dim=1)

    def decode_from_latent(self, z, mask_num=None, mask_cat=None, mask_ord=None):
        """Decode a batch of latent vectors.

        Returns a 9-tuple for API compatibility with external callers.
        cat_logits, ord_logits, cat_mask_logits and ord_mask_logits are always
        empty lists since this VAE only handles numeric variables.

        Args:
            z (torch.Tensor): Latent vectors (B, z_dim).
            mask_num (torch.Tensor | None): Numeric presence mask (B, n_num).
            mask_cat: Ignored.
            mask_ord: Ignored.

        Returns:
            tuple:
                (num_mu, gmm_pi_logits, gmm_mus, gmm_log_sigmas,
                 [], [], num_mask_logits, [], [])
        """
        dec_in = self._prepare_dec_input(z, mask_num)
        h = self.dec_fc(dec_in)
        B = h.shape[0]

        if self.n_num > 0:
            gmm_pi_logits  = self.dec_gmm_pi(h).view(B, self.n_num, self.K)
            gmm_mus        = self.dec_gmm_mu(h).view(B, self.n_num, self.K)
            gmm_log_sigmas = self.dec_gmm_logsigma(h).view(B, self.n_num, self.K).clamp(-5, 5)
            if self.min_component_std > 0:
                # width = exp(log width) + minimum. Done here, so training, checks and generation get the same width
                gmm_log_sigmas = torch.log(torch.exp(gmm_log_sigmas) + self.min_component_std)
            weights = F.softmax(gmm_pi_logits, dim=-1)   # (B, n_num, K)
            num_mu  = (weights * gmm_mus).sum(-1)        # (B, n_num)
            if self.corr_mix is not None:
                num_mu = self.corr_mix(num_mu)
        else:
            gmm_pi_logits  = torch.empty(B, 0, self.K, device=h.device)
            gmm_mus        = torch.empty(B, 0, self.K, device=h.device)
            gmm_log_sigmas = torch.empty(B, 0, self.K, device=h.device)
            num_mu         = torch.empty(B, 0, device=h.device)

        num_mask_logits = self.dec_mask_latent(z) if self.missing_head_input == "latent" else self.dec_mask_num(h)

        return (
            num_mu,
            gmm_pi_logits,
            gmm_mus,
            gmm_log_sigmas,
            [],
            [],
            num_mask_logits,
            [],
            [],
        )

    # Full forward pass
    def forward(self, x_num, x_cat=None, x_ord=None, mask_num=None, mask_cat=None, mask_ord=None):
        """Run the complete VAE pipeline: encode → sample → decode.

        Args:
            x_num (torch.Tensor): Numeric values (B, n_num).
            mask_num (torch.Tensor): Numeric presence mask (B, n_num).
            x_cat, x_ord, mask_cat, mask_ord: Ignored (kept for API compatibility).

        Returns:
            tuple:
                num_mu, gmm_pi_logits, gmm_mus, gmm_log_sigmas,
                cat_logits (=[]), ord_out (=[]),
                num_mask_logits, cat_mask_logits (=[]), ord_mask_logits (=[]),
                mu, logvar
        """

        mu, logvar = self.encode(x_num, mask_num=mask_num)
        z = self.reparameterize(mu, logvar)
        (
            num_mu,
            gmm_pi_logits,
            gmm_mus,
            gmm_log_sigmas,
            cat_logits,
            ord_out,
            num_mask_logits,
            cat_mask_logits,
            ord_mask_logits,
        ) = self.decode_from_latent(z, mask_num)
        return (
            num_mu,
            gmm_pi_logits,
            gmm_mus,
            gmm_log_sigmas,
            cat_logits,
            ord_out,
            num_mask_logits,
            cat_mask_logits,
            ord_mask_logits,
            mu,
            logvar,
        )


# ---------------------------------------------------------------------------
# 3b. Decoding in the order of training (missing_head_input: latent)
# ---------------------------------------------------------------------------


def real_continuous_values(processed_csv: str, continuous_cols: list[str]) -> pd.DataFrame:
    """The real values of the continuous columns, in normal scores (NaN = missing).

    Read as the training reads the processed dataset: row 0 (the types) is skipped, the rows keep their order,
    so row i is the patient of latent i.

    Args:
        processed_csv (str): The processed dataset (row 0 = types).
        continuous_cols (list[str]): The columns of the continuous VAE, in its order.

    Returns:
        pd.DataFrame: One column per continuous column, one row per patient (index 0, 1, ...).

    Raises:
        ValueError: If a column is not in the processed dataset.
    """
    data = pd.read_csv(processed_csv, low_memory=False).iloc[1:]
    absent = [c for c in continuous_cols if c not in data.columns]
    if absent:
        raise ValueError(f"{processed_csv}: continuous columns of the VAE not in the dataset: {absent}")
    return data[continuous_cols].apply(pd.to_numeric, errors="coerce").reset_index(drop=True)


def real_presence(processed_csv: str, continuous_cols: list[str]) -> np.ndarray:
    """The real pattern of the continuous columns: 1 where a patient has a value, 0 where it is missing.

    Read as the training reads the processed dataset (real_continuous_values): row i is the patient of latent i.

    Args:
        processed_csv (str): The processed dataset (row 0 = types).
        continuous_cols (list[str]): The columns of the continuous VAE, in its order.

    Returns:
        np.ndarray: float32, shape (patients, columns).

    Raises:
        ValueError: If a column is not in the processed dataset.
    """
    return real_continuous_values(processed_csv, continuous_cols).notna().to_numpy(dtype=np.float32)


def observed_cells(presence_probs: torch.Tensor, presence_rates: np.ndarray) -> torch.Tensor:
    """Choose the observed cells: in each column, the round(rate x patients) cells with the highest probability.

    Each column gets exactly its real share of observed cells (a column without missing cell gets none missing).
    Ties keep the row order.

    Args:
        presence_probs (torch.Tensor): Probability that each cell has a value, shape (patients, columns).
        presence_rates (np.ndarray): The real share of observed cells of each column, shape (columns,).

    Returns:
        torch.Tensor: The pattern, 1 = observed, 0 = missing, same shape and device as presence_probs.

    Raises:
        ValueError: If there is not one rate per column, or a rate is outside [0, 1].
    """
    n_rows, n_cols = presence_probs.shape
    if len(presence_rates) != n_cols:
        raise ValueError(f"{len(presence_rates)} presence rates for {n_cols} columns")
    if np.any((presence_rates < 0) | (presence_rates > 1)):
        raise ValueError("a presence rate is outside [0, 1]")
    pattern = torch.zeros_like(presence_probs)
    for j, rate in enumerate(presence_rates):
        n_observed = int(round(float(rate) * n_rows))
        order = torch.argsort(presence_probs[:, j], descending=True, stable=True)
        pattern[order[:n_observed], j] = 1.0
    return pattern


def decode_with_predicted_pattern(model: TabVAE, z: torch.Tensor, presence_rates: np.ndarray) -> tuple[tuple, torch.Tensor]:
    """Decode in the order of training: the missing cells from the latent first, then the values with that pattern.

    1. the probability that each cell has a value, from the latent only (missing_head_input: latent);
    2. the observed cells, each column with its real share (observed_cells);
    3. the decoder with the latent and this pattern, the situation it was trained in.
    The caller draws the values and leaves the cells of pattern 0 missing.

    Args:
        model (TabVAE): A continuous VAE with missing_head_input "latent".
        z (torch.Tensor): Latent vectors, shape (patients, z_dim).
        presence_rates (np.ndarray): The real share of observed cells of each column (real_presence(...).mean(0)).

    Returns:
        tuple[tuple, torch.Tensor]: The outputs of decode_from_latent with that pattern, and the pattern.

    Raises:
        ValueError: If the model predicts the missing cells from the decoder state (latent_and_pattern).
    """
    if model.missing_head_input != "latent":
        raise ValueError("decode_with_predicted_pattern needs a continuous VAE trained with missing_head_input: latent")
    pattern = observed_cells(torch.sigmoid(model.dec_mask_latent(z)), presence_rates)
    return model.decode_from_latent(z, pattern), pattern


# ---------------------------------------------------------------------------
# 4. Loss functions
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 4b. SSIM correlation loss helpers (numeric features)
# ---------------------------------------------------------------------------


def _gaussian_kernel_2d(size: int, sigma: float, device) -> torch.Tensor:
    """Build a 2-D Gaussian kernel of shape [1, 1, size, size] for SSIM convolution."""
    coords = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    kernel = g.unsqueeze(0) * g.unsqueeze(1)
    return kernel.unsqueeze(0).unsqueeze(0)


def _ssim_2d(A: torch.Tensor, B: torch.Tensor, kernel: torch.Tensor,
             c1: float = 1e-4, c2: float = 9e-4) -> torch.Tensor:
    """Compute SSIM between two [F, F] matrices using a sliding Gaussian convolution."""
    pad = kernel.shape[-1] // 2
    A = A.unsqueeze(0).unsqueeze(0)
    B = B.unsqueeze(0).unsqueeze(0)
    mu_A  = F.conv2d(A,   kernel, padding=pad)
    mu_B  = F.conv2d(B,   kernel, padding=pad)
    sig_A = F.conv2d(A*A, kernel, padding=pad) - mu_A ** 2
    sig_B = F.conv2d(B*B, kernel, padding=pad) - mu_B ** 2
    sig_AB= F.conv2d(A*B, kernel, padding=pad) - mu_A * mu_B
    num = (2 * mu_A * mu_B + c1) * (2 * sig_AB + c2)
    den = (mu_A ** 2 + mu_B ** 2 + c1) * (sig_A + sig_B + c2)
    return (num / den).mean()


def _block_corr_loss(C_real: torch.Tensor, C_hat: torch.Tensor,
                     groups: list) -> torch.Tensor:
    """L1 on mean off-diagonal correlations per questionnaire block."""
    device = C_real.device
    losses = []
    for idx in groups:
        if len(idx) < 2:
            continue
        t = torch.tensor(idx, dtype=torch.long, device=device)
        block_real = C_real[t][:, t]
        block_hat  = C_hat[t][:, t]
        off = 1.0 - torch.eye(len(idx), device=device)
        l = (off * (block_hat - block_real).abs()).sum() / (off.sum() + 1e-8)
        losses.append(l)
    if not losses:
        return torch.tensor(0.0, device=device)
    return torch.stack(losses).mean()


def _cluster_order(C_real: torch.Tensor) -> torch.Tensor:
    """Return a hierarchical-clustering sort order for the correlation matrix.

    Groups correlated features into adjacent positions so that strong
    correlations (even between distant features) move near the diagonal and
    are captured by the local SSIM kernel.

    Args:
        C_real (torch.Tensor): Correlation matrix of shape (F, F).

    Returns:
        torch.Tensor: Index tensor of shape (F,) for reordering rows and columns.
    """
    import scipy.cluster.hierarchy as sch

    C_np = C_real.detach().cpu().numpy()
    dist = 1.0 - np.abs(C_np)
    np.fill_diagonal(dist, 0.0)
    dist = np.clip((dist + dist.T) / 2.0, 0.0, None)
    condensed = dist[np.triu_indices_from(dist, k=1)]
    linkage = sch.linkage(condensed, method="average")
    order = sch.leaves_list(sch.optimal_leaf_ordering(linkage, condensed))
    return torch.tensor(order, dtype=torch.long, device=C_real.device)


def ssim_correlation_loss_cont(
    num_mu: torch.Tensor,
    x_num: torch.Tensor,
    mask_num: torch.Tensor,
    mask_threshold: float,
    alpha: float,
    min_batch: int,
    questionnaire_groups=None,
) -> torch.Tensor:
    """Masked L1 + SSIM loss on the numeric correlation matrix.

    Features are reordered by hierarchical clustering on C_real before SSIM
    so that strongly correlated pairs are adjacent and captured by the local
    kernel. The masked L1 is computed before reordering (global, no spatial bias).

    Args:
        num_mu (Tensor)          : Reconstructed numeric values (B, n_num).
        x_num (Tensor)           : Real numeric values (B, n_num).
        mask_num (Tensor)        : Observation mask (B, n_num); 1 = present.
        questionnaire_groups     : Ignored (no a-priori structure used here).
        mask_threshold (float)   : |r| threshold for the binary mask.
        alpha (float)            : Weight between L1 and SSIM (0 = pure SSIM, 1 = pure L1).
        min_batch (int)          : Minimum batch size to activate the loss.

    Returns:
        torch.Tensor: Scalar loss (0.0 if too few features or samples).
    """
    device = num_mu.device
    B, F_size = num_mu.shape

    if B < min_batch or F_size < 2:
        return torch.tensor(0.0, device=device)

    def _norm(x):
        return (x - x.mean(0)) / (x.std(0) + 1e-8)

    fully_observed = mask_num.all(dim=1)
    if fully_observed.sum() < min_batch:
        x_num_clean = x_num.clone()
        col_means = (x_num * mask_num).sum(0) / (mask_num.sum(0) + 1e-8)
        for j in range(F_size):
            x_num_clean[~mask_num[:, j].bool(), j] = col_means[j]
    else:
        x_num_clean = x_num[fully_observed]
        num_mu = num_mu[fully_observed]

    C_hat  = _norm(num_mu).T  @ _norm(num_mu)  / num_mu.shape[0]
    C_real = _norm(x_num_clean).T @ _norm(x_num_clean) / x_num_clean.shape[0]

    # Global masked L1 (before any reordering: captures every correlation)
    mask = (C_real.abs() > mask_threshold).float()
    if mask.sum() < 4:
        return torch.tensor(0.0, device=device)
    l1 = (mask * (C_hat - C_real).abs()).sum() / (mask.sum() + 1e-8)

    # SSIM on the matrices reordered by hierarchical clustering
    order = _cluster_order(C_real)
    C_real_s = C_real[order][:, order]
    C_hat_s  = C_hat[order][:, order]
    mask_s   = mask[order][:, order]

    k_size = min(7, F_size if F_size % 2 == 1 else F_size - 1)
    kernel = _gaussian_kernel_2d(k_size, sigma=1.5, device=device)
    ssim_val  = _ssim_2d(C_real_s * mask_s, C_hat_s * mask_s, kernel)
    ssim_loss = 1.0 - ssim_val.clamp(-1, 1)

    return alpha * l1 + (1.0 - alpha) * ssim_loss


# ---------------------------------------------------------------------------
# 4b'. Quantile-matching loss (vae.continuous_training.quantile_loss_weight)
# ---------------------------------------------------------------------------


def differentiable_mixture_draw(
    gmm_pi_logits: torch.Tensor, gmm_mus: torch.Tensor, gmm_log_sigmas: torch.Tensor, gumbel_tau: float
) -> torch.Tensor:
    """One value per patient and column drawn from the decoder's mixture, differentiable.

    The component is chosen by Gumbel-softmax weights (temperature gumbel_tau), the value is that
    component's mean plus Gaussian noise times its spread (reparameterisation). Used by the correlation
    loss and the quantile-matching loss, which share one draw per batch.

    Args:
        gmm_pi_logits (torch.Tensor): Mixture logits (B, n_num, K).
        gmm_mus (torch.Tensor): Component means (B, n_num, K).
        gmm_log_sigmas (torch.Tensor): Component log spreads (B, n_num, K).
        gumbel_tau (float): Gumbel-softmax temperature, > 0.

    Returns:
        torch.Tensor: The drawn values (B, n_num).
    """
    gumbel_w = F.gumbel_softmax(gmm_pi_logits, tau=gumbel_tau, hard=False)  # (B, n_num, K)
    eps = torch.randn_like(gmm_mus)
    sigma = torch.exp(gmm_log_sigmas).clamp(1e-4, 1e4)
    return (gumbel_w * (gmm_mus + eps * sigma)).sum(-1)


def quantile_matching_loss(
    drawn: torch.Tensor, x_num: torch.Tensor, mask_num: torch.Tensor, tail_share: float, tail_boost: float
) -> torch.Tensor:
    """Distance between the batch distribution of the drawn values and of the real values, tilted to the tails.

    Per column, on the patients observed in that column: both sets of values are sorted and the k-th drawn
    value is compared with the k-th real value (a 1-D Wasserstein-2 between the two batch distributions):

        loss_j = sum_k w_k (drawn_(k) - real_(k))^2 / sum_k w_k
        w_k    = tail_boost if rank k is in the outer tail_share of the ranks (half on each side), else 1

    The loss is the mean over the columns with at least 2 observed values. Only the distributions matter:
    which drawn value belongs to which patient does not. A decoder that pulls the extremes toward the middle
    has sorted drawn values inside the sorted real ones at both ends, hence a positive loss there.

    Args:
        drawn (torch.Tensor): Values drawn from the decoder (B, n_num).
        x_num (torch.Tensor): The real values (B, n_num).
        mask_num (torch.Tensor): Observation mask (B, n_num); 1 = observed.
        tail_share (float): Share of the ranks counted as tails, in (0, 1), e.g. 0.1 = the outer 5 % on each side.
        tail_boost (float): Weight of the tail ranks, >= 1 (1 = plain Wasserstein-2).

    Returns:
        torch.Tensor: Scalar loss (0.0 if no column has 2 observed values).

    Raises:
        ValueError: If tail_share is not in (0, 1) or tail_boost < 1.
    """
    if not 0 < tail_share < 1:
        raise ValueError(f"tail_share must be in (0, 1), got {tail_share}")
    if tail_boost < 1:
        raise ValueError(f"tail_boost must be >= 1, got {tail_boost}")
    losses = []
    for j in range(drawn.shape[1]):
        observed = mask_num[:, j] > 0.5
        n = int(observed.sum())
        if n < 2:
            continue
        drawn_sorted = torch.sort(drawn[observed, j]).values
        real_sorted = torch.sort(x_num[observed, j]).values
        position = (torch.arange(n, device=drawn.device, dtype=drawn.dtype) + 0.5) / n  # rank as a share
        in_tail = (position < tail_share / 2) | (position > 1 - tail_share / 2)
        weights = torch.where(in_tail, torch.full_like(position, tail_boost), torch.ones_like(position))
        losses.append((weights * (drawn_sorted - real_sorted) ** 2).sum() / weights.sum())
    if not losses:
        return torch.tensor(0.0, device=drawn.device)
    return torch.stack(losses).mean()


# ---------------------------------------------------------------------------
# 4c. VAE loss
# ---------------------------------------------------------------------------


def observed_average(values: torch.Tensor, mask: torch.Tensor, reconstruction_average: str) -> torch.Tensor:
    """Average a per-cell loss over the observed cells, as vae.continuous_training.reconstruction_average says.

    cells:   sum over the observed cells / their number (a column with few observed cells weighs little).
    columns: each column averaged over its own observed cells, then the mean over the columns that have at least
             one observed cell in the batch (every column weighs the same). 0 when no cell is observed.

    Args:
        values (torch.Tensor): The loss of each cell, shape (B, n_num), finite where mask is 1.
        mask (torch.Tensor): 1 = observed, 0 = missing, same shape.
        reconstruction_average (str): "cells" or "columns".

    Returns:
        torch.Tensor: A scalar.

    Raises:
        ValueError: If reconstruction_average is unknown.
    """
    if reconstruction_average == "cells":
        return (values * mask).sum() / (mask.sum() + 1e-8)          # the operations made before the setting
    if reconstruction_average != "columns":
        raise ValueError(f"reconstruction_average: expected one of {RECONSTRUCTION_AVERAGES}, "
                         f"got {reconstruction_average!r}")
    observed = mask.sum(0)                                          # observed cells of each column
    has_cells = observed > 0
    if not bool(has_cells.any()):
        return values.new_zeros(())
    per_column = (values * mask).sum(0)[has_cells] / observed[has_cells]
    return per_column.mean()


def vae_loss(
    num_mu,
    gmm_pi_logits,
    gmm_mus,
    gmm_log_sigmas,
    cat_logits,
    ord_logits,
    num_mask_logits,
    cat_mask_logits,
    ord_mask_logits,
    x_num,
    x_cat,
    x_ord,
    mask_num,
    mask_cat,
    mask_ord,
    mu,
    logvar,
    cat_cardinalities=None,
    ord_cardinalities=None,
    *,
    beta,
    mask_weight,
    ssim_mask_threshold,
    ssim_alpha,
    ssim_min_batch,
    mean_anchor_weight,
    gumbel_tau,
    corr_ssim_weight=0.0,
    questionnaire_groups=None,
    quantile_loss_weight=0.0,
    quantile_tail_share=None,
    quantile_tail_boost=None,
    reconstruction_average="cells",
):
    """Compute the total VAE loss for a numeric tabular batch.

    The loss is:
        L = rec_num + β·KLD + mask_weight·mask_loss
            (+ corr_ssim_weight·ssim_loss) (+ quantile_loss_weight·quantile_loss)

    Both optional terms use one draw from the mixture (differentiable_mixture_draw); no random number
    is drawn when both weights are 0. The score of the VAE search calls this with both weights at 0
    (the ELBO alone, comparable between configurations).

    Args:
        num_mu (torch.Tensor)          : Numeric reconstructions (B, n_num).
        gmm_pi_logits / gmm_mus / gmm_log_sigmas: GMM params (B, n_num, K).
        cat_logits, ord_logits         : Ignored (always empty lists).
        num_mask_logits (Tensor)       : Numeric mask predictions (B, n_num).
        cat_mask_logits, ord_mask_logits: Ignored (always empty lists).
        x_num (torch.Tensor)           : Target numeric values (B, n_num).
        x_cat, x_ord                   : Ignored.
        mask_num (torch.Tensor)        : Numeric presence mask (B, n_num).
        mask_cat, mask_ord             : Ignored.
        mu (torch.Tensor)              : Latent mean (B, z_dim).
        logvar (torch.Tensor)          : Latent log-variance (B, z_dim).
        cat_cardinalities, ord_cardinalities: Ignored.
        beta (float)                   : Weight on the KL divergence term.
        mask_weight (float)            : Weight on the mask prediction loss.
        ssim_mask_threshold (float)    : |r| below which a correlation is ignored by the SSIM loss.
        ssim_alpha (float)             : Weight of the L1 part vs the SSIM part of the SSIM loss.
        ssim_min_batch (int)           : Batches smaller than this skip the SSIM loss.
        mean_anchor_weight (float)     : Weight of the loss term keeping the mixture mean on the real value.
        gumbel_tau (float)             : Temperature of the Gumbel sampling used by the SSIM and quantile losses.
        corr_ssim_weight (float)       : Weight of the correlation (SSIM) loss; 0 = off.
        quantile_loss_weight (float)   : Weight of the quantile-matching loss; 0 = off.
        quantile_tail_share (float | None): Share of the ranks counted as tails (quantile_matching_loss).
        quantile_tail_boost (float | None): Weight of the tail ranks (quantile_matching_loss).
        reconstruction_average (str)   : How rec_num averages the observed cells: "cells" (as before the setting)
                                         or "columns" (observed_average). The other terms do not change.

    Returns:
        tuple[Tensor x 8]:
            total_loss, rec_num, rec_cat (=0), rec_ord (=0), kld, mask_loss, ssim_loss, quantile_loss

    Raises:
        ValueError: If quantile_loss_weight > 0 without quantile_tail_share and quantile_tail_boost,
            or if reconstruction_average is unknown.
    """
    if quantile_loss_weight > 0 and (quantile_tail_share is None or quantile_tail_boost is None):
        raise ValueError("quantile_loss_weight > 0 needs quantile_tail_share and quantile_tail_boost")
    if reconstruction_average not in RECONSTRUCTION_AVERAGES:
        raise ValueError(f"reconstruction_average: expected one of {RECONSTRUCTION_AVERAGES}, "
                         f"got {reconstruction_average!r}")

    device = mu.device

    # Numeric reconstruction — GMM NLL: -log Σ_k π_k N(x | μ_k, σ_k)
    rec_num = torch.tensor(0.0, device=device)

    rec_num_mean = torch.tensor(0.0, device=device)

    if x_num.numel() > 0 and gmm_mus.numel() > 0:
        log_pi  = F.log_softmax(gmm_pi_logits, dim=-1)                    # (B, n_num, K)
        sigmas  = torch.exp(gmm_log_sigmas).clamp(min=1e-4, max=1e4)      # (B, n_num, K)
        x_exp   = x_num.unsqueeze(-1).expand_as(gmm_mus)                  # (B, n_num, K)
        log_p_k = Normal(gmm_mus, sigmas).log_prob(x_exp)                 # (B, n_num, K)
        log_p   = torch.logsumexp(log_pi + log_p_k, dim=-1)               # (B, n_num)
        rec_num = observed_average(-log_p, mask_num, reconstruction_average)

        # Mean anchor: MSE between weighted mean Σ_k π_k·μ_k and the real value.
        # A small weight (mean_anchor_weight) prevents GMM drift without collapsing to a single component.
        gmm_mean = (F.softmax(gmm_pi_logits, dim=-1) * gmm_mus).sum(-1)   # (B, n_num)
        rec_num_mean = ((gmm_mean - x_num) ** 2 * mask_num).sum() / (mask_num.sum() + 1e-8)

    # KL divergence
    kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

    # Mask prediction loss (numeric only)
    mask_loss = torch.tensor(0.0, device=device)

    if num_mask_logits is not None and mask_num is not None and mask_num.numel() > 0:
        num_mask_loss = F.binary_cross_entropy_with_logits(
            num_mask_logits.squeeze(-1), mask_num
        )
        mask_loss += num_mask_loss

    # Accumulate total loss, skipping any NaN components
    total_loss = torch.tensor(0.0, device=device)

    if x_num.numel() > 0 and gmm_mus.numel() > 0:
        total_loss += rec_num + mean_anchor_weight * rec_num_mean

    if not torch.isnan(kld):
        total_loss += beta * kld
    else:
        print("Warning: KLD is NaN, skipping")

    if not torch.isnan(mask_loss):
        total_loss += mask_weight * mask_loss
    else:
        print("Warning: mask_loss is NaN, skipping")

    # One differentiable draw shared by the SSIM and quantile losses (none when both are off,
    # so the random numbers of a training without them are unchanged)
    drawn = None
    if (corr_ssim_weight > 0.0 or quantile_loss_weight > 0.0) and gmm_mus.numel() > 0:
        drawn = differentiable_mixture_draw(gmm_pi_logits, gmm_mus, gmm_log_sigmas, gumbel_tau)  # (B, n_num)

    # SSIM correlation loss
    ssim_loss = torch.tensor(0.0, device=device)
    if corr_ssim_weight > 0.0 and drawn is not None:
        ssim_loss = ssim_correlation_loss_cont(
            num_mu=drawn,
            x_num=x_num,
            mask_num=mask_num,
            mask_threshold=ssim_mask_threshold,
            alpha=ssim_alpha,
            min_batch=ssim_min_batch,
            questionnaire_groups=questionnaire_groups,
        )
        if not torch.isnan(ssim_loss):
            total_loss += corr_ssim_weight * ssim_loss
        else:
            ssim_loss = torch.tensor(0.0, device=device)

    # Quantile-matching loss: the drawn distribution against the real one, tails weighted more
    quantile_loss = torch.tensor(0.0, device=device)
    if quantile_loss_weight > 0.0 and drawn is not None:
        quantile_loss = quantile_matching_loss(drawn, x_num, mask_num, quantile_tail_share, quantile_tail_boost)
        if not torch.isnan(quantile_loss):
            total_loss += quantile_loss_weight * quantile_loss
        else:
            quantile_loss = torch.tensor(0.0, device=device)

    if torch.isnan(total_loss):
        print("Warning: total_loss is NaN, setting to 0")
        total_loss = torch.tensor(0.0, device=device)

    return (
        total_loss,
        rec_num,
        torch.tensor(0.0, device=device),
        torch.tensor(0.0, device=device),
        kld,
        mask_loss,
        ssim_loss,
        quantile_loss,
    )


# ---------------------------------------------------------------------------
# 5. Training pipeline
# ---------------------------------------------------------------------------


def train_vae(
    X_num,
    X_cat=None,
    X_ord=None,
    cat_cardinalities=None,
    ord_cardinalities=None,
    *,
    out_prefix,
    batch_size,
    epochs,
    z_dim,
    val_ratio,
    patience,
    beta_init,
    beta_min,
    beta_max,
    target_kld,
    Kp,
    Ki,
    hidden_dim,
    corr_ssim_weight,
    n_gmm_components,
    learning_rate,
    weight_decay,
    grad_clip,
    mask_weight,
    ssim_mask_threshold,
    ssim_alpha,
    ssim_min_batch,
    mean_anchor_weight,
    gumbel_tau,
    quantile_loss_weight,
    quantile_tail_share,
    quantile_tail_boost,
    missing_head_input="latent_and_pattern",
    min_component_std=0.0,
    reconstruction_average="cells",
    device="cuda" if torch.cuda.is_available() else "cpu",
    questionnaire_groups=None,
):
    """Train a TabVAE with adaptive β scheduling via a PI controller.

    Training uses early stopping: if validation loss does not improve for
    `patience` epochs the loop exits. The weights of the best epoch are saved
    to `{out_prefix}_vae.pth`, but they are NOT reloaded: the model returned
    is the one of the last epoch (SCIENCE_NOTES.md, note 14).

    Args:
        X_num (np.ndarray): Numeric data (N, n_num).
        X_cat, X_ord: Ignored (kept for API compatibility).
        cat_cardinalities, ord_cardinalities: Ignored.
        out_prefix (str): Filename prefix for the best-model checkpoint (.pth).
        batch_size (int): Mini-batch size.
        epochs (int): Maximum number of training epochs.
        z_dim (int): Latent space dimensionality.
        val_ratio (float): Fraction of data held out for validation.
        patience (int): Early-stopping patience (epochs without improvement).
        beta_init (float): Initial value of β.
        beta_min (float): Hard lower bound on β.
        beta_max (float): Hard upper bound on β.
        target_kld (float): Desired KL divergence (PI controller set-point).
        Kp (float): Proportional gain of the β PI controller.
        Ki (float): Integral gain of the β PI controller.
        hidden_dim (int): Hidden layer width.
        n_gmm_components (int): Gaussians mixed per continuous column.
        learning_rate (float): Adam learning rate.
        weight_decay (float): Adam weight decay.
        grad_clip (float): Gradient-norm clipping threshold.
        mask_weight (float): Weight of the missing-value mask loss.
        ssim_mask_threshold (float): |r| below which the SSIM loss ignores a correlation.
        ssim_alpha (float): Weight of the L1 part vs the SSIM part of the SSIM loss.
        ssim_min_batch (int): Batches smaller than this skip the SSIM loss.
        mean_anchor_weight (float): Weight of the mixture-mean anchor term.
        gumbel_tau (float): Gumbel-softmax temperature of the SSIM and quantile losses.
        quantile_loss_weight (float): Weight of the quantile-matching loss (0 = off, the training made before
            this setting); its value per epoch is printed in the log.
        quantile_tail_share (float): Share of the ranks counted as tails by the quantile-matching loss.
        quantile_tail_boost (float): Weight of the tail ranks in the quantile-matching loss.
        missing_head_input (str): vae.continuous_training.missing_head_input: what the head predicting the missing
            cells reads, "latent_and_pattern" (as before) or "latent".
        min_component_std (float): vae.continuous_training.min_component_std: smallest width of a mixture
            component, in normal scores (0 = no minimum, as before).
        reconstruction_average (str): vae.continuous_training.reconstruction_average: "cells" (as before) or
            "columns" (every column weighs the same in the likelihood term), in training and validation.
        device (str): Torch device string ("cuda" or "cpu").

    Returns:
        tuple: (model, best_epoch, best_val_loss, beta, True,
                best_rec_num, best_rec_cat, best_rec_ord); model is the
                last epoch's, the other values are those of the best epoch
                except beta (the last value).
    """

    # Dataset and DataLoaders
    full_ds = TabularDataset(X_num, None, None)
    val_size = int(len(full_ds) * val_ratio)
    train_size = len(full_ds) - val_size
    train_ds, val_ds = random_split(full_ds, [train_size, val_size])

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    # Model and optimiser
    model = TabVAE(
        n_num=X_num.shape[1] if X_num is not None else 0,
        z_dim=z_dim,
        hidden_dim=hidden_dim,
        n_gmm_components=n_gmm_components,
        missing_head_input=missing_head_input,
        min_component_std=min_component_std,
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    # Training state
    best_val_loss = float("inf")
    best_epoch = 0
    best_rec_num = 0.0
    best_rec_cat = 0.0
    best_rec_ord = 0.0
    wait = 0
    beta = beta_init
    I_term = 0.0

    # Lists to store loss history for plotting
    train_rec_num_history = []
    train_rec_cat_history = []
    train_rec_ord_history = []
    val_rec_num_history = []
    val_rec_cat_history = []
    val_rec_ord_history = []
    kld_history = []
    train_loss_history = []
    val_loss_history = []
    beta_history = []

    bar = output.progress_bar(range(epochs))                           # progress bar: terminal only
    for epoch in bar:
        # Training pass
        model.train()
        train_loss = 0.0
        train_samples = 0
        epoch_kld = 0.0
        kld_batches = 0
        epoch_rec_num = 0.0
        epoch_rec_cat = 0.0
        epoch_rec_ord = 0.0
        epoch_quantile = 0.0

        for x_num, x_cat, x_ord, mask_num, mask_cat, mask_ord in train_dl:
            x_num = x_num.to(device)
            mask_num = mask_num.to(device)
            bs = x_num.shape[0]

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
                mu,
                logvar,
            ) = model(x_num, mask_num=mask_num)

            loss, rn, rc, ro, kld, mask_loss, ssim_l, quantile_l = vae_loss(
                num_mu,
                gmm_pi_logits,
                gmm_mus,
                gmm_log_sigmas,
                cat_logits,
                ord_logits,
                num_mask_logits,
                cat_mask_logits,
                ord_mask_logits,
                x_num,
                x_cat,
                x_ord,
                mask_num,
                mask_cat,
                mask_ord,
                mu,
                logvar,
                beta=beta,
                mask_weight=mask_weight,
                ssim_mask_threshold=ssim_mask_threshold,
                ssim_alpha=ssim_alpha,
                ssim_min_batch=ssim_min_batch,
                mean_anchor_weight=mean_anchor_weight,
                gumbel_tau=gumbel_tau,
                corr_ssim_weight=corr_ssim_weight,
                questionnaire_groups=questionnaire_groups,
                quantile_loss_weight=quantile_loss_weight,
                quantile_tail_share=quantile_tail_share,
                quantile_tail_boost=quantile_tail_boost,
                reconstruction_average=reconstruction_average,
            )

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()

            train_loss += loss.item() * bs
            train_samples += bs
            epoch_kld += kld.item()
            kld_batches += 1
            epoch_rec_num += rn.item() * bs
            epoch_rec_cat += rc.item() * bs
            epoch_rec_ord += ro.item() * bs
            epoch_quantile += quantile_l.item() * bs

        epoch_kld /= kld_batches
        train_loss /= train_samples
        epoch_rec_num /= train_samples
        epoch_rec_cat /= train_samples
        epoch_rec_ord /= train_samples
        epoch_quantile /= train_samples

        if epoch >= epochs - 10:
            pass  # beta does not change any more
        else:
            e = epoch_kld - target_kld
            P_term = Kp * e
            saturated_low  = (beta <= beta_min) and (e < 0)
            saturated_high = (beta >= beta_max) and (e > 0)
            if not (saturated_low or saturated_high):
                I_term += Ki * e
            # if beta_min < beta < beta_max:
            #     I_term += Ki * e
            beta = beta_min + P_term + I_term
            beta = float(np.clip(beta, beta_min, beta_max))

        # Validation pass
        model.eval()
        val_loss = 0.0
        val_samples = 0
        mu_vals = []
        val_rec_num = 0.0
        val_rec_cat = 0.0
        val_rec_ord = 0.0

        with torch.no_grad():
            for x_num, x_cat, x_ord, mask_num, mask_cat, mask_ord in val_dl:
                x_num = x_num.to(device)
                mask_num = mask_num.to(device)
                bs = x_num.shape[0]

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
                    mu,
                    logvar,
                ) = model(x_num, mask_num=mask_num)

                mu_vals.append(mu.cpu().numpy())

                loss, rn_val, rc_val, ro_val, kld_val, mask_loss_val, ssim_val, _ = vae_loss(
                    num_mu,
                    gmm_pi_logits,
                    gmm_mus,
                    gmm_log_sigmas,
                    cat_logits,
                    ord_logits,
                    num_mask_logits,
                    cat_mask_logits,
                    ord_mask_logits,
                    x_num,
                    x_cat,
                    x_ord,
                    mask_num,
                    mask_cat,
                    mask_ord,
                    mu,
                    logvar,
                    beta=beta,
                    mask_weight=mask_weight,
                    ssim_mask_threshold=ssim_mask_threshold,
                    ssim_alpha=ssim_alpha,
                    ssim_min_batch=ssim_min_batch,
                    mean_anchor_weight=mean_anchor_weight,
                    gumbel_tau=gumbel_tau,
                    corr_ssim_weight=corr_ssim_weight,
                    questionnaire_groups=questionnaire_groups,
                    quantile_loss_weight=quantile_loss_weight,
                    quantile_tail_share=quantile_tail_share,
                    quantile_tail_boost=quantile_tail_boost,
                    reconstruction_average=reconstruction_average,
                )

                val_loss += loss.item() * bs
                val_samples += bs
                val_rec_num += rn_val.item() * bs
                val_rec_cat += rc_val.item() * bs
                val_rec_ord += ro_val.item() * bs

        val_loss /= val_samples
        val_rec_num /= val_samples
        val_rec_cat /= val_samples
        val_rec_ord /= val_samples

        # Latent-space diagnostics
        Z_val = np.concatenate(mu_vals, axis=0)
        df_latent_val = pd.DataFrame(
            Z_val, columns=[f"z{i}" for i in range(Z_val.shape[1])]
        )

        latent_variance = df_latent_val.var(axis=0).mean()

        latent_corr = df_latent_val.corr(method="spearman")
        latent_independence = (
            1
            - np.abs(
                latent_corr.values[np.triu_indices_from(latent_corr.values, k=1)]
            ).mean()
        )

        # Store history for plotting
        train_rec_num_history.append(epoch_rec_num)
        train_rec_cat_history.append(epoch_rec_cat)
        train_rec_ord_history.append(epoch_rec_ord)
        val_rec_num_history.append(val_rec_num)
        val_rec_cat_history.append(val_rec_cat)
        val_rec_ord_history.append(val_rec_ord)
        kld_history.append(epoch_kld)
        train_loss_history.append(train_loss)
        val_loss_history.append(val_loss)
        beta_history.append(beta)

        ssim_str = f" | ssim={ssim_val.item():.4f}" if corr_ssim_weight > 0.0 else ""
        # the quantile term unweighted, to compare its size with rec_num when choosing its weight
        quantile_str = f" | quantile={epoch_quantile:.4f}" if quantile_loss_weight > 0.0 else ""
        print(
            f"Epoch {epoch+1}/{epochs} | beta={beta:.5f} | KLD={epoch_kld:.4f} | train={train_loss:.4f} | val={val_loss:.4f} | rec_num={epoch_rec_num:.4f} | rec_cat={epoch_rec_cat:.4f} | rec_ord={epoch_rec_ord:.4f} | latent_var={latent_variance:.4f} | latent_indep={latent_independence:.4f}"
            + ssim_str + quantile_str,
            file=output.log,                                            # the epoch line: log only
        )
        bar.set_postfix_str(f"beta={beta:.4f} KLD={epoch_kld:.3f} train={train_loss:.3f} val={val_loss:.3f}")

        # Early stopping and checkpointing
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            wait = 0
            torch.save(model.state_dict(), f"{out_prefix}_vae.pth")
            best_rec_num = epoch_rec_num
            best_rec_cat = epoch_rec_cat
            best_rec_ord = epoch_rec_ord
        else:
            wait += 1
            if wait >= patience:
                bar.close()
                print("Early stopping triggered")
                break
    bar.close()

    # Save loss history to file for plotting
    history = {
        "train_rec_num": train_rec_num_history,
        "train_rec_cat": train_rec_cat_history,
        "train_rec_ord": train_rec_ord_history,
        "val_rec_num": val_rec_num_history,
        "val_rec_cat": val_rec_cat_history,
        "val_rec_ord": val_rec_ord_history,
        "kld": kld_history,
        "train_loss": train_loss_history,
        "val_loss": val_loss_history,
        "beta_history": beta_history,
        "best_epoch": best_epoch,
    }

    import pickle

    with open(f"{out_prefix}_loss_history.pkl", "wb") as f:
        pickle.dump(history, f)
    print(f"Loss history saved to {out_prefix}_loss_history.pkl")

    return (
        model,
        best_epoch,
        best_val_loss,
        beta,
        True,
        best_rec_num,
        best_rec_cat,
        best_rec_ord,
    )


def encode_dataset_and_save(
    model,
    X_num,
    X_cat=None,
    X_ord=None,
    out_file="latents.npy",
    device="cuda" if torch.cuda.is_available() else "cpu",
    use_probabilistic_masks=True,
):
    """Encode the entire dataset with a trained TabVAE and save the latents.

    Args:
        model (nn.Module): Trained TabVAE.
        X_num (np.ndarray | None): Numeric data (N, n_num).
        X_cat, X_ord: Ignored (kept for API compatibility).
        out_file (str): Path where the (N, z_dim) array will be saved (.npy).
        device (str): Inference device ("cuda" or "cpu").

    Raises:
        ValueError: If X_num is None.
    """

    model.eval()
    with torch.no_grad():

        if X_num is not None:
            N = X_num.shape[0]
        else:
            raise ValueError("X_num is None")

        mask_num = (~np.isnan(X_num)).astype(np.float32)
        X_num = np.nan_to_num(X_num, nan=0.0)

        X_num_t = torch.from_numpy(X_num.astype(np.float32)).to(device)
        mask_num_t = torch.from_numpy(mask_num).to(device)

        mu, logvar = model.encode(X_num_t, mask_num=mask_num_t)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std

        np.save(out_file, z.cpu().numpy())
