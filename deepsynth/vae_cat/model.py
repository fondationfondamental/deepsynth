"""deepsynth/vae_cat/model.py

VAE for categorical and ordinal tabular data with missing-value support.

Encodes each patient's categorical and ordinal features into a continuous
latent vector z, then reconstructs the original columns via per-feature
output heads. Numeric features are not handled here; see vae_continue for
the continuous-variable VAE.

Pipeline:
    processed CSV  →  TabularDataset
                   →  TabVAE (encode → reparameterize → decode)
                   →  train_vae() with adaptive β via PI controller
                   →  encode_dataset_and_save() → latents.npy

Module structure:
    1. ResidualMLP           – encoder backbone (projection + N residual FFN blocks)
    2. TabularDataset        – PyTorch Dataset wrapping cat / ord arrays
    3. TabVAE                – full VAE model (encode / reparameterize / decode)
    4. Loss functions        – ordinal_loss(), ssim_correlation_loss(), vae_loss()
    5. Training pipeline     – train_vae()
    6. Inference helper      – encode_dataset_and_save()
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split

from deepsynth.utils import output
from deepsynth.utils.ordinal_level import ordinal_level
from deepsynth.utils.training_config import BETA_ERROR_SIGNS, ORDINAL_EXPECTED_LEVELS

# ---------------------------------------------------------------------------
# 1. Encoder backbone
# ---------------------------------------------------------------------------


class ResidualMLP(nn.Module):
    """Encoder backbone: optional input projection + N residual FFN blocks.

    Args:
        hidden_dim: width of all internal layers.
        n_layers: number of residual blocks.
        in_dim: if provided, a Linear(in_dim → hidden_dim) is prepended.
        dropout: dropout inside each FFN block.
    """

    def __init__(self, hidden_dim=128, n_layers=2, in_dim=None, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden_dim) if in_dim is not None else None
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim * 4),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim * 4, hidden_dim),
            )
            for _ in range(n_layers)
        ])

    def forward(self, x):
        if self.proj is not None:
            x = self.proj(x)
        for block in self.blocks:
            x = x + block(x)
        return x


# ---------------------------------------------------------------------------
# 2. Dataset
# ---------------------------------------------------------------------------


class TabularDataset(Dataset):
    """PyTorch Dataset wrapping numeric, categorical and ordinal arrays.

    Missing values are encoded differently per type:
      - Numeric  : NaN → 0, presence tracked by a float32 mask.
      - Cat/Ord  : -1  → presence tracked by a float32 mask.

    Args:
        X_num (np.ndarray | None): Float32 array of shape (N, n_num).
        X_cat (np.ndarray | None): Int array of shape (N, n_cat); -1 = missing.
        X_ord (np.ndarray | None): Int array of shape (N, n_ord); -1 = missing.
    """

    def __init__(self, X_num, X_cat, X_ord):
        self.mask_num = None
        self.mask_cat = None
        self.mask_ord = None
        self.X_num = None
        self.X_cat = None
        self.X_ord = None

        if X_num is not None:
            self.mask_num = (~np.isnan(X_num)).astype(np.float32)
            X_num = np.nan_to_num(X_num, nan=0.0)
            self.X_num = X_num.astype(np.float32)
        else:
            self.X_num = None

        if X_cat is not None:
            X_cat = X_cat.copy()

            if np.issubdtype(X_cat.dtype, np.floating):
                X_cat = np.where(np.isnan(X_cat), -1, X_cat)

            self.mask_cat = (X_cat != -1).astype(np.float32)
            self.X_cat = X_cat.astype(np.int64)

        if X_ord is not None:
            X_ord = X_ord.copy()

            if np.issubdtype(X_ord.dtype, np.floating):
                X_ord = np.where(np.isnan(X_ord), -1, X_ord)

            self.mask_ord = (X_ord != -1).astype(np.float32)
            self.X_ord = X_ord.astype(np.int64)
        else:
            self.X_ord = None

    def __len__(self):
        """Return the number of rows in the dataset.

        Checks each modality in order and returns the row count of the first
        non-None array.

        Returns:
            int: Number of samples.

        Raises:
            ValueError: If all three arrays are None.
        """

        if self.X_num is not None:
            return self.X_num.shape[0]

        if self.X_cat is not None:
            return self.X_cat.shape[0]

        if self.X_ord is not None:
            return self.X_ord.shape[0]

        raise ValueError("Empty Dataset")

    def __getitem__(self, idx):
        """Return one sample as a 6-tuple of tensors.

        Returns:
            tuple: (num, cat, ord, mask_num, mask_cat, mask_ord)
                Each element is a torch.Tensor; empty tensors (shape [0]) are
                returned for absent modalities.
        """

        num = (
            torch.from_numpy(self.X_num[idx])
            if self.X_num is not None
            else torch.empty(0)
        )
        cat = (
            torch.from_numpy(self.X_cat[idx])
            if self.X_cat is not None
            else torch.empty(0, dtype=torch.int64)
        )
        ord = (
            torch.from_numpy(self.X_ord[idx])
            if self.X_ord is not None
            else torch.empty(0, dtype=torch.int64)
        )

        mask_num = (
            torch.from_numpy(self.mask_num[idx])
            if self.mask_num is not None
            else torch.empty(0)
        )
        mask_cat = (
            torch.from_numpy(self.mask_cat[idx])
            if self.mask_cat is not None
            else torch.empty(0)
        )
        mask_ord = (
            torch.from_numpy(self.mask_ord[idx])
            if self.mask_ord is not None
            else torch.empty(0)
        )

        return num, cat, ord, mask_num, mask_cat, mask_ord


# ---------------------------------------------------------------------------
# 3. Model: TabVAE
# ---------------------------------------------------------------------------


class TabVAE(nn.Module):
    """Variational Autoencoder for categorical and ordinal tabular data.

    Architecture Overview:

    Encoder
    -------
    Each categorical and ordinal column is embedded (Embedding(c+1)). The
    embeddings and the presence masks of all columns are concatenated and
    passed through a ResidualMLP encoder (two residual FFN blocks with
    LayerNorm). The result is projected to μ and log σ² via two separate
    linear heads. The layers cat_token_proj and ord_token_proj
    (Linear(emb_dim+1, hidden_dim) per column) are built but not used: they
    stay so that saved checkpoints keep loading.

    Decoder
    -------
    z (sampled from q(z|x)) is passed through two FC layers.  Separate
    output heads reconstruct:
      - Cat/Ord  : Logits over categories (cross-entropy / ordinal BCE)
      - Masks    : Binary logits predicting which values were observed

    Args:
        cat_cardinalities (list[int]): Number of categories per cat feature.
        ord_cardinalities (list[int] | None): Number of levels per ord feature.
        emb_dim (int): Base embedding size (capped at 50).
        hidden_dim (int): Width of the FC layers.
        z_dim (int): Dimensionality of the latent space.
    """

    def __init__(
        self,
        cat_cardinalities,
        ord_cardinalities=None,
        *,
        emb_dim,
        hidden_dim,
        z_dim,
        aux_cond_indices=None,
        aux_cond_cardinalities=None,
        # n_num kept for backward-compat call sites; always treated as 0
        n_num=0,
    ):
        """
        Architecture Overview:

        1. Input Processing:
            - Categorical: Embedding + mask → projection to hidden_dim
            - Ordinal: Embedding + mask → projection to hidden_dim

        2. Encoder Pipeline:
            - Concatenate all processed features
            - ResidualMLP (in_dim → hidden_dim → 2 residual FFN blocks)
            - Split into μ (mean) and logvar (log-variance) for latent space

        3. Decoder Pipeline:
            - FC layers from z to hidden_dim
            - Multi-head reconstruction:
                * Categorical: Cross-Entropy per variable
                * Ordinal: Cumulative probability loss per variable
                * Masks: Binary Cross-Entropy for missing value prediction

        Args:
            cat_cardinalities (list[int]): Cardinalities for categorical features
            ord_cardinalities (list[int] | None): Cardinalities for ordinal features
            emb_dim (int): Embedding dimension (capped at 50 for efficiency)
            hidden_dim (int): Hidden dimension for all layers
            z_dim (int): Latent space dimension
        """
        super().__init__()
        self.cat_cardinalities = cat_cardinalities
        self.n_cat = len(cat_cardinalities)

        self.ord_cardinalities = ord_cardinalities or []
        self.n_ord = len(self.ord_cardinalities)

        # Auxiliary heads: predict COND_COLS from mu to structure the latent
        self.aux_cond_indices = list(aux_cond_indices) if aux_cond_indices else []
        self.aux_cond_cardinalities = (
            list(aux_cond_cardinalities) if aux_cond_cardinalities else []
        )
        self.n_aux_cond = len(self.aux_cond_cardinalities)
        if self.n_aux_cond > 0:
            self.aux_heads = nn.ModuleList(
                [nn.Linear(z_dim, card) for card in self.aux_cond_cardinalities]
            )
        else:
            self.aux_heads = nn.ModuleList([])

        # Embedding tables
        self.embs = nn.ModuleList(
            [nn.Embedding(c + 1, min(50, emb_dim)) for c in cat_cardinalities]
        )
        self.ord_embs = nn.ModuleList(
            [nn.Embedding(c + 1, min(50, emb_dim)) for c in self.ord_cardinalities]
        )

        # Not used by encode(): kept because every saved checkpoint holds their weights, and the loading refuses a
        # checkpoint with layers the model lacks (utils/vae_rebuild.load_state_dict_checked)
        self.cat_token_proj = nn.ModuleList(
            [nn.Linear(e.embedding_dim + 1, hidden_dim) for e in self.embs]
        )
        self.ord_token_proj = nn.ModuleList(
            [nn.Linear(e.embedding_dim + 1, hidden_dim) for e in self.ord_embs]
        )

        # Encoder: flat concat → ResidualMLP → μ / logvar

        enc_in = (
            sum(e.embedding_dim for e in self.embs)  # cat embeddings
            + self.n_cat  # cat masks
            + sum(e.embedding_dim for e in self.ord_embs)  # ord embeddings
            + self.n_ord  # ord masks
        )

        self.enc = ResidualMLP(hidden_dim=hidden_dim, n_layers=2, in_dim=enc_in)

        self.fc_mu = nn.Linear(hidden_dim, z_dim)
        self.fc_logvar = nn.Linear(hidden_dim, z_dim)

        # Decoder: z → FC → output heads
        dec_in = z_dim
        self.dec_fc = nn.Sequential(
            nn.Linear(dec_in, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # Reconstruction heads
        self.dec_cat = nn.ModuleList(
            [nn.Linear(hidden_dim, c + 1) for c in cat_cardinalities]
        )

        self.dec_ord = nn.ModuleList(
            [nn.Linear(hidden_dim, c + 1) for c in (ord_cardinalities or [])]
        )

        # Missing-value mask prediction heads (one logit per feature)
        self.dec_mask_cat = nn.ModuleList(
            [nn.Linear(hidden_dim, 1) for _ in cat_cardinalities]
        )
        self.dec_mask_ord = nn.ModuleList(
            [nn.Linear(hidden_dim, 1) for _ in (ord_cardinalities or [])]
        )

    # Encoder
    def encode(self, x_num, x_cat, x_ord, mask_num, mask_cat, mask_ord):
        """Encode categorical/ordinal inputs to latent distribution parameters (μ, logvar).

        Missing values are replaced by a dedicated sentinel embedding/token so
        the encoder always receives a valid input, while the mask tensors tell
        the model which values were actually observed.

        Args:
            x_num: Unused (kept for API compatibility); pass empty tensor or None.
            x_cat (torch.Tensor): Categorical codes (B, n_cat); -1 = missing.
            x_ord (torch.Tensor): Ordinal codes (B, n_ord);    -1 = missing.
            mask_num: Unused (kept for API compatibility).
            mask_cat (torch.Tensor): Categorical presence mask (B, n_cat).
            mask_ord (torch.Tensor): Ordinal presence mask (B, n_ord).

        Returns:
            tuple[torch.Tensor, torch.Tensor]:
                - mu     : Mean of the approximate posterior q(z|x) (B, z_dim).
                - logvar : Log-variance of q(z|x) (B, z_dim).
        """
        parts = []

        if self.n_cat > 0:
            # Replace missing indices (-1) with the sentinel embedding index c
            x_cat_fixed = x_cat.clone()
            for i, c in enumerate(self.cat_cardinalities):
                missing_token = c
                x_cat_fixed[:, i] = torch.where(
                    mask_cat[:, i].bool(),
                    x_cat[:, i],
                    torch.full_like(x_cat[:, i], missing_token),
                )

            embs = [emb(x_cat_fixed[:, i]) for i, emb in enumerate(self.embs)]
            embs = torch.cat(embs, dim=1)

            parts.append(embs)
            parts.append(mask_cat)

        if self.n_ord > 0:

            x_ord_fixed = x_ord.clone()

            for i, c in enumerate(self.ord_cardinalities):
                missing_token = c
                x_ord_fixed[:, i] = torch.where(
                    mask_ord[:, i].bool(),
                    x_ord[:, i],
                    torch.full_like(x_ord[:, i], missing_token),
                )

            ord_embs = [emb(x_ord_fixed[:, i]) for i, emb in enumerate(self.ord_embs)]
            ord_embs = torch.cat(ord_embs, dim=1)

            parts.append(ord_embs)
            parts.append(mask_ord)

        # Combine all parts and pass through encoder
        x = torch.cat(parts, dim=1)
        h = self.enc(x)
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

    def compute_aux_loss(self, mu, x_cat):
        """Cross-entropy supervision on the latent mean for COND_COLS.

        Forces the latent space to geometrically encode the conditioning
        variables: each aux head predicts a COND_COL from the full mu,
        creating gradient pressure that structures those latent dimensions.

        Args:
            mu (torch.Tensor): Latent mean (B, z_dim).
            x_cat (torch.Tensor): Categorical codes (B, n_cat).

        Returns:
            torch.Tensor: Scalar mean aux cross-entropy (0 if no aux heads).
        """
        if self.n_aux_cond == 0:
            return torch.tensor(0.0, device=mu.device)
        total = torch.tensor(0.0, device=mu.device)
        for k, (idx, head) in enumerate(zip(self.aux_cond_indices, self.aux_heads)):
            logits = head(mu)  # (B, card)
            targets = x_cat[:, idx].long()
            valid = targets != -1  # -1 is the actual missing value in X_cat
            if valid.any():
                total += F.cross_entropy(logits[valid], targets[valid])
        return total / max(self.n_aux_cond, 1)

    def decode_from_latent(self, z, mask_num=None):
        """Decode a batch of latent vectors.

        mask_num is accepted for API compatibility but ignored (n_num is always 0).

        Args:
            z (torch.Tensor): Latent vectors (B, z_dim).
            mask_num: Unused; kept so external callers need not change their signatures.

        Returns:
            tuple:
                - num_out          : Empty tensor (B, 0) — no numeric features.
                - cat_logits       : List of categorical logit tensors [(B, cᵢ+1)].
                - ord_out          : List of ordinal logit tensors [(B, oᵢ+1)].
                - num_mask_logits  : Empty tensor (B, 0) — no numeric masks.
                - cat_mask_logits  : List of cat mask logits [(B, 1)].
                - ord_mask_logits  : List of ord mask logits [(B, 1)].
        """
        B = z.shape[0]
        h = self.dec_fc(z)
        cat_logits = [head(h) for head in self.dec_cat]
        ord_out = [head(h) for head in self.dec_ord]
        cat_mask_logits = [head(h) for head in self.dec_mask_cat]
        ord_mask_logits = [head(h) for head in self.dec_mask_ord]

        return (
            torch.empty(B, 0, device=z.device),
            cat_logits,
            ord_out,
            torch.empty(B, 0, device=z.device),
            cat_mask_logits,
            ord_mask_logits,
        )

    # Full forward pass
    def forward(self, x_num, x_cat, x_ord, mask_num, mask_cat, mask_ord):
        """Run the complete VAE pipeline: encode → sample → decode.

        x_num and mask_num are accepted for API compatibility but ignored.

        Args:
            x_num: Unused (kept for API compatibility).
            x_cat (torch.Tensor): Categorical codes (B, n_cat); -1 = missing.
            x_ord (torch.Tensor): Ordinal codes (B, n_ord);    -1 = missing.
            mask_num: Unused (kept for API compatibility).
            mask_cat (torch.Tensor): Categorical presence mask (B, n_cat).
            mask_ord (torch.Tensor): Ordinal presence mask (B, n_ord).

        Returns:
            tuple: All decoder outputs plus the latent distribution parameters:
                num_out (empty), cat_logits, ord_out,
                num_mask_logits (empty), cat_mask_logits, ord_mask_logits,
                mu, logvar
        """
        B = x_cat.shape[0]
        mu, logvar = self.encode(x_num, x_cat, x_ord, mask_num, mask_cat, mask_ord)
        z = self.reparameterize(mu, logvar)
        (
            _,
            cat_logits,
            ord_out,
            _,
            cat_mask_logits,
            ord_mask_logits,
        ) = self.decode_from_latent(z)
        return (
            torch.empty(B, 0, device=x_cat.device),
            cat_logits,
            ord_out,
            torch.empty(B, 0, device=x_cat.device),
            cat_mask_logits,
            ord_mask_logits,
            mu,
            logvar,
        )


# ---------------------------------------------------------------------------
# 4. Loss functions
# ---------------------------------------------------------------------------


def ordinal_loss(logits, targets, mask):
    """
    Cumulative probability loss for ordinal variables.

    Args:
        logits (torch.Tensor): Ordinal logits (B, C) where C is number of classes
        targets (torch.Tensor): Target ordinal values (B,)
        mask (torch.Tensor): Presence mask (B,) for missing values

    Returns:
        torch.Tensor: Ordinal loss averaged over present values

    Purpose: Preserve ordinal relationships in categorical predictions
    """
    B, C = logits.shape

    # Cumulative probabilities P(y <= k) for k = 0..C-2
    cum_probs = torch.cumsum(F.softmax(logits, dim=1), dim=1)[:, :-1]  # (B, C-1)

    # For each threshold k: binary label = 1 if target <= k
    k = torch.arange(C - 1, device=logits.device).unsqueeze(0)  # (1, C-1)
    targets_exp = targets.unsqueeze(1).float()  # (B, 1)
    binary_labels = (targets_exp <= k).float()  # (B, C-1)

    # BCE for each threshold
    eps = 1e-6
    cum_probs = cum_probs.clamp(eps, 1 - eps)
    bce = -(
        binary_labels * torch.log(cum_probs)
        + (1 - binary_labels) * torch.log(1 - cum_probs)
    )  # (B, C-1)

    # Average over thresholds, masked
    loss = bce.mean(dim=1)  # (B,)
    loss = loss * mask
    return loss.sum() / (mask.sum() + 1e-8)


# ---------------------------------------------------------------------------
# 4b. SSIM correlation loss helpers
# ---------------------------------------------------------------------------


def _gaussian_kernel_2d(size: int, sigma: float, device) -> torch.Tensor:
    """Build a 2-D Gaussian kernel of shape [1, 1, size, size] for SSIM convolution."""
    coords = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    kernel = g.unsqueeze(0) * g.unsqueeze(1)           # [size, size]
    return kernel.unsqueeze(0).unsqueeze(0)             # [1, 1, size, size]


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


def _logits_to_expected(cat_logits, ord_logits, ordinal_expected_level="sigmoid_sum") -> torch.Tensor | None:
    """Convert cat/ord logits to continuous values of shape [B, F].

    Categorical columns give the expected class index; ordinal columns give ordinal_level (deepsynth/utils/
    ordinal_level.py) with vae.categorical_training.ordinal_expected_level.

    Args:
        cat_logits (list[torch.Tensor]): Categorical logits [(B, c_i + 1)].
        ord_logits (list[torch.Tensor]): Ordinal logits [(B, o_i + 1)], the last column being the missing class.
        ordinal_expected_level (str): "sigmoid_sum" (as before the setting) or "softmax".

    Returns:
        torch.Tensor | None: (B, F), the categorical columns first; None if there is no column.
    """
    parts = []
    for l in cat_logits:
        if l.shape[1] == 0:
            continue
        idx = torch.arange(l.shape[1], dtype=l.dtype, device=l.device)
        parts.append((F.softmax(l, dim=1) * idx).sum(1, keepdim=True))
    for l in ord_logits:
        if l.shape[1] == 0:
            continue
        parts.append(ordinal_level(l, ordinal_expected_level))
    return torch.cat(parts, dim=1) if parts else None


def _block_corr_loss(C_real: torch.Tensor, C_hat: torch.Tensor,
                     groups: list[list[int]]) -> torch.Tensor:
    """L1 on mean off-diagonal correlations per questionnaire block.

    For each feature group (one questionnaire), compares the reconstructed
    vs. real mean off-diagonal correlation. Measures whether the intra-
    questionnaire correlation ratio is preserved.
    """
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


def ssim_correlation_loss(
    cat_logits,
    ord_logits,
    x_cat: torch.Tensor,
    x_ord: torch.Tensor,
    mask_threshold: float,
    alpha: float,
    min_batch: int,
    questionnaire_groups=None,
    ordinal_expected_level: str = "sigmoid_sum",
) -> torch.Tensor:
    """SSIM loss on the correlation matrix of the categorical/ordinal variables.

    Steps:
      1. Turn the logits into continuous values (expected values).
      2. Compute the Pearson matrix of the reconstruction (C_hat) and of the real data (C_real).
      3. Binary mask on the cells where |C_real| > threshold: the gradient focuses on the
         pairs that are really correlated.
      4. Masked L1 + 1 - SSIM on the masked matrices.
      5. (optional) L1 on the mean correlations of each questionnaire block, for the
         ratio between questionnaires.

    Args:
        cat_logits       : list of tensors [B, c_i + 1] (categorical logits).
        ord_logits       : list of tensors [B, o_i] (ordinal logits).
        x_cat            : real categorical codes [B, n_cat].
        x_ord            : real ordinal codes [B, n_ord].
        questionnaire_groups : list of lists of indices (the variables of each questionnaire).
        mask_threshold   : |r| threshold of the binary mask.
        alpha            : weight of the L1 term against the SSIM term.
        min_batch        : smallest batch size for which the loss is computed.
        ordinal_expected_level : the number of an ordinal column, "sigmoid_sum" or "softmax" (ordinal_level).

    Returns:
        Scalar tensor (0.0 if there are not enough variables or rows).
    """
    device = x_cat.device if x_cat.numel() > 0 else x_ord.device
    B = x_cat.shape[0] if x_cat.numel() > 0 else x_ord.shape[0]

    if B < min_batch:
        return torch.tensor(0.0, device=device)

    # --- Decoded values, as continuous [B, F] ---
    x_hat = _logits_to_expected(cat_logits, ord_logits, ordinal_expected_level)
    if x_hat is None or x_hat.shape[1] < 2:
        return torch.tensor(0.0, device=device)

    # --- Real values, as continuous [B, F] (codes as float) ---
    real_parts = []
    if x_cat.numel() > 0:
        real_parts.append(x_cat.float())
    if x_ord.numel() > 0:
        real_parts.append(x_ord.float())
    x_real = torch.cat(real_parts, dim=1)

    # --- Per-variable normalisation ---
    def _norm(x):
        return (x - x.mean(0)) / (x.std(0) + 1e-8)

    C_hat  = _norm(x_hat).T  @ _norm(x_hat)  / B   # [F, F]
    C_real = _norm(x_real).T @ _norm(x_real) / B    # [F, F]

    # --- Binary mask on the correlated cells ---
    mask = (C_real.abs() > mask_threshold).float()
    if mask.sum() < 4:
        return torch.tensor(0.0, device=device)

    # --- Masked L1 ---
    n_active = mask.sum() + 1e-8
    l1 = (mask * (C_hat - C_real).abs()).sum() / n_active

    # --- SSIM on the masked matrices ---
    F_size = C_real.shape[0]
    k_size = min(7, F_size if F_size % 2 == 1 else F_size - 1)
    kernel = _gaussian_kernel_2d(k_size, sigma=1.5, device=device)
    ssim_val  = _ssim_2d(C_real * mask, C_hat * mask, kernel)
    ssim_loss = 1.0 - ssim_val.clamp(-1, 1)

    loss = alpha * l1 + (1.0 - alpha) * ssim_loss

    # --- Ratio between questionnaires, by blocks ---
    if questionnaire_groups is not None:
        loss = loss + 0.1 * _block_corr_loss(C_real, C_hat, questionnaire_groups)

    return loss


# ---------------------------------------------------------------------------
# 4c. VAE loss
# ---------------------------------------------------------------------------


def vae_loss(
    num_out,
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
    cat_cardinalities,
    ord_cardinalities,
    beta,
    mask_weight,
    ssim_mask_threshold,
    ssim_alpha,
    ssim_min_batch,
    corr_ssim_weight=0.0,
    questionnaire_groups=None,
    ordinal_expected_level="sigmoid_sum",
):
    """Compute the total VAE loss for a categorical/ordinal tabular batch.

    The loss is:
        L = rec_cat + rec_ord + β·KLD + mask_weight·mask_loss

    where:
      - rec_cat   : Masked cross-entropy per categorical feature, averaged.
      - rec_ord   : Masked cumulative-BCE per ordinal feature, averaged.
      - KLD       : KL divergence  −½ Σ(1 + logvar - μ² - e^logvar).
      - mask_loss : BCE predicting which values were observed
                    (categorical, ordinal), averaged per group.

    Missing values (mask == 0) are excluded from reconstruction terms so
    the model is not penalised for imputing unobserved data.

    num_out, num_mask_logits, x_num, mask_num are accepted for API
    compatibility with external callers but are ignored here (n_num == 0).

    Args:
        num_out: Unused (kept for API compatibility).
        cat_logits (list[Tensor])      : Categorical logits [(B, cᵢ+1)].
        ord_logits (list[Tensor])      : Ordinal logits [(B, oᵢ+1)].
        num_mask_logits: Unused (kept for API compatibility).
        cat_mask_logits (list[Tensor]) : Cat. mask logits [(B, 1)].
        ord_mask_logits (list[Tensor]) : Ord. mask logits [(B, 1)].
        x_num: Unused (kept for API compatibility).
        x_cat (torch.Tensor)           : Target categorical codes (B, n_cat).
        x_ord (torch.Tensor)           : Target ordinal codes (B, n_ord).
        mask_num: Unused (kept for API compatibility).
        mask_cat (torch.Tensor)        : Categorical presence mask (B, n_cat).
        mask_ord (torch.Tensor)        : Ordinal presence mask (B, n_ord).
        mu (torch.Tensor)              : Latent mean (B, z_dim).
        logvar (torch.Tensor)          : Latent log-variance (B, z_dim).
        cat_cardinalities (list[int])  : Number of classes per cat. feature.
        ord_cardinalities (list[int])  : Number of levels per ord. feature.
        beta (float)                   : Weight on the KL divergence term.
        mask_weight (float)            : Weight on the mask prediction loss.
        ssim_mask_threshold (float)    : |r| below which a correlation is ignored by the SSIM loss.
        ssim_alpha (float)             : Weight of the L1 part vs the SSIM part of the SSIM loss.
        ssim_min_batch (int)           : Batches smaller than this skip the SSIM loss.
        ordinal_expected_level (str)   : The number of an ordinal column in the SSIM loss, "sigmoid_sum" (as
                                         before the setting) or "softmax" (deepsynth/utils/ordinal_level.py).

    Returns:
        tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
            total_loss, rec_num (0), rec_cat, rec_ord, kld, mask_loss, ssim_loss
    """

    device = mu.device

    # Numeric reconstruction: always 0 (n_num == 0 for this VAE)
    rec_num = torch.tensor(0.0, device=device)

    # Categorical reconstruction (masked cross-entropy)
    rec_cat = torch.tensor(0.0, device=device)
    if len(cat_logits) > 0:
        total = torch.tensor(0.0, device=device)
        for i, logits in enumerate(cat_logits):
            targets = x_cat[:, i]
            missing_token = cat_cardinalities[i]
            targets = torch.where(
                mask_cat[:, i].bool(), targets, torch.full_like(targets, missing_token)
            )
            ce = F.cross_entropy(logits, targets, reduction="none")
            total += (ce * mask_cat[:, i]).sum() / (mask_cat[:, i].sum() + 1e-8)
        rec_cat = total / len(cat_logits)

    # Ordinal reconstruction (cumulative-BCE per feature)
    rec_ord = torch.tensor(0.0, device=device)
    if len(ord_logits) > 0:
        total = torch.tensor(0.0, device=device)
        for i, logits in enumerate(ord_logits):
            targets = x_ord[:, i]
            missing_token = ord_cardinalities[i]
            targets = torch.where(
                mask_ord[:, i].bool(), targets, torch.full_like(targets, missing_token)
            )
            total += ordinal_loss(logits, targets, mask_ord[:, i])
        rec_ord = total / len(ord_logits)

    # KL divergence
    kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

    # Mask prediction loss
    mask_loss = torch.tensor(0.0, device=device)

    if (
        cat_mask_logits is not None
        and mask_cat is not None
        and len(cat_mask_logits) > 0
    ):
        cat_mask_total = torch.tensor(0.0, device=device)
        for i, logits in enumerate(cat_mask_logits):
            cat_mask_bce = F.binary_cross_entropy_with_logits(
                logits.squeeze(-1), mask_cat[:, i]
            )
            cat_mask_total += cat_mask_bce
        mask_loss += cat_mask_total / len(cat_mask_logits)

    if (
        ord_mask_logits is not None
        and mask_ord is not None
        and len(ord_mask_logits) > 0
    ):
        ord_mask_total = torch.tensor(0.0, device=device)
        for i, logits in enumerate(ord_mask_logits):
            ord_mask_bce = F.binary_cross_entropy_with_logits(
                logits.squeeze(-1), mask_ord[:, i]
            )
            ord_mask_total += ord_mask_bce
        mask_loss += ord_mask_total / len(ord_mask_logits)

    # SSIM correlation loss (cat/ord structural similarity)
    ssim_loss = torch.tensor(0.0, device=device)
    if corr_ssim_weight > 0.0:
        ssim_loss = ssim_correlation_loss(
            cat_logits=cat_logits,
            ord_logits=ord_logits,
            x_cat=x_cat,
            x_ord=x_ord,
            mask_threshold=ssim_mask_threshold,
            alpha=ssim_alpha,
            min_batch=ssim_min_batch,
            questionnaire_groups=questionnaire_groups,
            ordinal_expected_level=ordinal_expected_level,
        )

    total_loss = (
        rec_num
        + rec_cat
        + rec_ord
        + beta * kld
        + mask_weight * mask_loss
        + corr_ssim_weight * ssim_loss
    )
    return total_loss, rec_num, rec_cat, rec_ord, kld, mask_loss, ssim_loss


# ---------------------------------------------------------------------------
# 5. Training pipeline
# ---------------------------------------------------------------------------


def update_beta(beta: float, integral: float, kld: float, target_kld: float, kp: float, ki: float,
                beta_min: float, beta_max: float, error_sign: str) -> tuple[float, float]:
    """One step of the PI controller that sets β from the KL divergence of the epoch.

    β = beta_min + kp·e + Σ ki·e, clipped to [beta_min, beta_max]. A positive error raises β. The integral stops
    growing while β sits at a limit and the error pushes further past it (anti-windup).

    The error e (vae.categorical_training.beta_error_sign):
      - kld_minus_target: e = KL − target. A KL above the target raises β, which pulls the latents back toward the
        prior; a KL below lowers it. The continuous VAE works this way.
      - target_minus_kld: e = target − KL, the opposite: a KL below the target raises β and pushes the KL further
        down, so β runs to a limit instead of settling. The categorical VAE's behaviour before this setting.

    Args:
        beta (float): β of the epoch that just ended.
        integral (float): Sum of ki·e so far.
        kld (float): Mean KL divergence of the epoch (per latent dimension).
        target_kld (float): The KL the controller aims at.
        kp (float): Proportional gain.
        ki (float): Integral gain.
        beta_min (float): Lowest β.
        beta_max (float): Highest β.
        error_sign (str): One of BETA_ERROR_SIGNS.

    Returns:
        tuple[float, float]: The new β and the new integral.

    Raises:
        ValueError: If error_sign is not one of BETA_ERROR_SIGNS.
    """
    if error_sign == "target_minus_kld":
        e = target_kld - kld
    elif error_sign == "kld_minus_target":
        e = kld - target_kld
    else:
        raise ValueError(f"error_sign: expected one of {BETA_ERROR_SIGNS}, got {error_sign!r}")
    p_term = kp * e
    saturated_low = (beta <= beta_min) and (e < 0)
    saturated_high = (beta >= beta_max) and (e > 0)
    if not (saturated_low or saturated_high):
        integral += ki * e
    beta = beta_min + p_term + integral
    return float(np.clip(beta, beta_min, beta_max)), integral


def train_vae(
    X_cat,
    X_ord,
    cat_cardinalities,
    ord_cardinalities,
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
    beta_error_sign,
    hidden_dim,
    emb_dim,
    corr_ssim_weight,
    learning_rate,
    weight_decay,
    grad_clip,
    mask_weight,
    ssim_mask_threshold,
    ssim_alpha,
    ssim_min_batch,
    ordinal_expected_level="sigmoid_sum",
    device="cuda" if torch.cuda.is_available() else "cpu",
    cond_cat_indices=None,
    cond_cardinalities_aux=None,
    aux_weight=None,
    questionnaire_groups=None,
    # X_num kept for backward-compat call sites; always ignored
    X_num=None,
):
    """Train a TabVAE with adaptive β scheduling via a PI controller.

    Training uses early stopping: if validation loss does not improve for
    `patience` epochs the loop exits and the best checkpoint is reloaded.

    Args:
        X_cat (np.ndarray): Categorical data (N, n_cat); -1 = missing.
        X_ord (np.ndarray): Ordinal data (N, n_ord); -1 = missing.
        cat_cardinalities (list[int]): Number of classes per cat. feature.
        ord_cardinalities (list[int]): Number of levels per ord. feature.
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
        beta_error_sign (str): The controller's error, one of BETA_ERROR_SIGNS (see update_beta).
        hidden_dim (int): Hidden layer width.
        emb_dim (int): Base embedding dimension for cat/ord features.
        learning_rate (float): Adam learning rate.
        weight_decay (float): Adam weight decay.
        grad_clip (float): Gradient-norm clipping threshold.
        mask_weight (float): Weight of the missing-value mask loss.
        ssim_mask_threshold (float): |r| below which the SSIM loss ignores a correlation.
        ssim_alpha (float): Weight of the L1 part vs the SSIM part of the SSIM loss.
        ssim_min_batch (int): Batches smaller than this skip the SSIM loss.
        ordinal_expected_level (str): vae.categorical_training.ordinal_expected_level: the number of an ordinal
            column in the SSIM loss, "sigmoid_sum" (as before) or "softmax".
        aux_weight (float | None): Weight of the conditioning-heads loss (required with cond_cat_indices).
        device (str): Torch device string ("cuda" or "cpu").

    Returns:
        tuple[nn.Module, float]: The trained TabVAE loaded with the best validation checkpoint,
            and the beta of the last epoch.
    """

    if cond_cat_indices and aux_weight is None:
        raise ValueError("aux_weight is required when cond_cat_indices is given")
    if beta_error_sign not in BETA_ERROR_SIGNS:
        raise ValueError(f"beta_error_sign: expected one of {BETA_ERROR_SIGNS}, got {beta_error_sign!r}")
    if ordinal_expected_level not in ORDINAL_EXPECTED_LEVELS:
        raise ValueError(f"ordinal_expected_level: expected one of {ORDINAL_EXPECTED_LEVELS}, "
                         f"got {ordinal_expected_level!r}")

    # Dataset and DataLoaders
    full_ds = TabularDataset(None, X_cat, X_ord)
    val_size = int(len(full_ds) * val_ratio)
    train_size = len(full_ds) - val_size
    train_ds, val_ds = random_split(full_ds, [train_size, val_size])

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    # Model and optimiser
    model = TabVAE(
        cat_cardinalities=cat_cardinalities,
        ord_cardinalities=ord_cardinalities,
        emb_dim=emb_dim,
        z_dim=z_dim,
        aux_cond_indices=cond_cat_indices,
        aux_cond_cardinalities=cond_cardinalities_aux,
        hidden_dim=hidden_dim,
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    # Training state
    best_val_loss = float("inf")
    wait = 0
    beta = beta_init
    I_term = 0.0

    bar = output.progress_bar(range(epochs))                           # progress bar: terminal only
    for epoch in bar:
        # Training pass
        model.train()
        train_loss = 0.0
        train_samples = 0
        epoch_kld = 0.0
        kld_batches = 0

        for x_num, x_cat, x_ord, mask_num, mask_cat, mask_ord in train_dl:
            x_cat = x_cat.to(device)
            x_ord = x_ord.to(device)
            mask_cat = mask_cat.to(device)
            mask_ord = mask_ord.to(device)
            bs = x_cat.shape[0]

            (
                num_out,
                cat_logits,
                ord_logits,
                num_mask_logits,
                cat_mask_logits,
                ord_mask_logits,
                mu,
                logvar,
            ) = model(x_num, x_cat, x_ord, mask_num, mask_cat, mask_ord)

            loss, _, _, _, kld, _, _ = vae_loss(
                num_out,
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
                cat_cardinalities,
                ord_cardinalities,
                beta=beta,
                mask_weight=mask_weight,
                ssim_mask_threshold=ssim_mask_threshold,
                ssim_alpha=ssim_alpha,
                ssim_min_batch=ssim_min_batch,
                corr_ssim_weight=corr_ssim_weight,
                questionnaire_groups=questionnaire_groups,
                ordinal_expected_level=ordinal_expected_level,
            )
            if model.n_aux_cond > 0:
                loss = loss + aux_weight * model.compute_aux_loss(mu, x_cat)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()

            train_loss += loss.item() * bs
            train_samples += bs
            epoch_kld += kld.item()
            kld_batches += 1

        epoch_kld /= kld_batches
        train_loss /= train_samples

        # PI controller (vae.categorical_training.beta_error_sign)
        beta, I_term = update_beta(beta, I_term, epoch_kld, target_kld, Kp, Ki, beta_min, beta_max, beta_error_sign)

        # Validation pass
        model.eval()
        val_loss = 0.0
        val_samples = 0
        mu_vals = []

        with torch.no_grad():
            for x_num, x_cat, x_ord, mask_num, mask_cat, mask_ord in val_dl:
                x_cat = x_cat.to(device)
                x_ord = x_ord.to(device)
                mask_cat = mask_cat.to(device)
                mask_ord = mask_ord.to(device)
                bs = x_cat.shape[0]

                (
                    num_out,
                    cat_logits,
                    ord_logits,
                    num_mask_logits,
                    cat_mask_logits,
                    ord_mask_logits,
                    mu,
                    logvar,
                ) = model(x_num, x_cat, x_ord, mask_num, mask_cat, mask_ord)

                mu_vals.append(mu.cpu().numpy())

                loss, _, _, _, _, _, ssim_val = vae_loss(
                    num_out,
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
                    cat_cardinalities,
                    ord_cardinalities,
                    beta=beta,
                    mask_weight=mask_weight,
                    ssim_mask_threshold=ssim_mask_threshold,
                    ssim_alpha=ssim_alpha,
                    ssim_min_batch=ssim_min_batch,
                    corr_ssim_weight=corr_ssim_weight,
                    questionnaire_groups=questionnaire_groups,
                    ordinal_expected_level=ordinal_expected_level,
                )
                if model.n_aux_cond > 0:
                    loss = loss + aux_weight * model.compute_aux_loss(mu, x_cat)

                val_loss += loss.item() * bs
                val_samples += bs

        val_loss /= val_samples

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

        ssim_str = f" | ssim={ssim_val.item():.4f}" if corr_ssim_weight > 0.0 else ""
        print(
            f"Epoch {epoch+1}/{epochs} | beta={beta:.5f} | KLD={epoch_kld:.4f} | "
            f"train={train_loss:.4f} | val={val_loss:.4f} | "
            f"latent_var={latent_variance:.4f} | latent_indep={latent_independence:.4f}"
            + ssim_str,
            file=output.log,                                            # the epoch line: log only
        )
        bar.set_postfix_str(f"beta={beta:.4f} KLD={epoch_kld:.3f} train={train_loss:.3f} val={val_loss:.3f}")

        # Early stopping and checkpointing
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            wait = 0
            torch.save(model.state_dict(), f"{out_prefix}_vae.pth")
        else:
            wait += 1
            if wait >= patience:
                bar.close()
                print("Early stopping triggered")
                break
    bar.close()

    model.load_state_dict(torch.load(f"{out_prefix}_vae.pth"))
    print(f"Best epoch: {best_epoch+1}")
    return model, beta


def encode_dataset_and_save(
    model,
    X_cat,
    X_ord,
    out_file="latents.npy",
    device="cuda" if torch.cuda.is_available() else "cpu",
    # X_num kept for backward-compat call sites; always ignored
    X_num=None,
):
    """Encode the entire dataset with a trained TabVAE and save the latents.

    Runs the encoder in inference mode so the latent representations are
    deterministic and reproducible.

    Args:
        model (nn.Module): Trained TabVAE.
        X_cat (np.ndarray | None): Categorical data (N, n_cat); -1 = missing.
        X_ord (np.ndarray | None): Ordinal data (N, n_ord); -1 = missing.
        out_file (str): Path where the (N, z_dim) array will be saved (.npy).
        device (str): Inference device ("cuda" or "cpu").

    Raises:
        ValueError: If both X_cat and X_ord are None.
    """

    model.eval()
    with torch.no_grad():

        if X_cat is not None:
            N = X_cat.shape[0]
        elif X_ord is not None:
            N = X_ord.shape[0]
        else:
            raise ValueError("All entries are None")

        # Numeric modality is absent — pass empty tensors to satisfy the API
        X_num_t = torch.empty((N, 0), device=device)
        mask_num_t = torch.empty((N, 0), device=device)

        if X_cat is not None:
            mask_cat = (~(X_cat == -1)).astype(np.float32)
            X_cat_t = torch.from_numpy(X_cat.astype(np.int64)).to(device)
            mask_cat_t = torch.from_numpy(mask_cat).to(device)
        else:
            X_cat_t = torch.empty((N, 0), dtype=torch.int64, device=device)
            mask_cat_t = torch.empty((N, 0), device=device)

        if X_ord is not None:
            mask_ord = (~(X_ord == -1)).astype(np.float32)
            X_ord_t = torch.from_numpy(X_ord.astype(np.int64)).to(device)
            mask_ord_t = torch.from_numpy(mask_ord).to(device)
        else:
            X_ord_t = torch.empty((N, 0), dtype=torch.int64, device=device)
            mask_ord_t = torch.empty((N, 0), device=device)

        mu, _ = model.encode(
            X_num_t, X_cat_t, X_ord_t, mask_num_t, mask_cat_t, mask_ord_t
        )

        np.save(out_file, mu.cpu().numpy())
