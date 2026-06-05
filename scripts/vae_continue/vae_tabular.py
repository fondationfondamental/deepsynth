"""scripts/vae/vae_tabular.py

VAE for mixed-type tabular data (numeric, categorical, ordinal) -> can handle missing values.

Pipeline:
    processed data → TabularDataset → TabVAE (encode → sample → decode) → latents.npy

Module structure:
    1. TransformerBlock      – self-attention encoder block used inside TabVAE
    2. TabularDataset        – PyTorch Dataset wrapping the three input arrays
    3. TabVAE                – full VAE model (encode / reparameterize / decode)
    4. Loss functions        – vae_loss() and ordinal_loss()
    5. Training pipeline     – train_vae()
    6. Inference helper      – encode_dataset_and_save()

"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from torch.distributions import Normal, MultivariateNormal

# ---------------------------------------------------------------------------
# 1. Transformer encoder
# ---------------------------------------------------------------------------


class TransformerBlock(nn.Module):
    """Transformer block for encoding tabular data.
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
        return self.encoder(x)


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
    """Variational Autoencoder for mixed-type tabular data.

    Architecture Overview:

    Encoder
    -------
    Each feature modality is independently projected to a common token
    dimension (hidden_dim):
      - Numeric  : (value, mask) → Linear(2, hidden_dim)
      - Cat/Ord  : Embedding(c+1) + mask → Linear(emb_dim+1, hidden_dim)

    All tokens are concatenated, passed through two FC layers, then through
    a TransformerBlock (to capture feature interactions).  The result is
    projected to μ and log σ² via two separate linear heads.

    Decoder
    -------
    z (sampled from q(z|x)) is concatenated with the numeric presence mask
    and passed through two FC layers.  Separate output heads reconstruct:
      - Numeric  : MSE-optimised scalar per feature
      - Cat/Ord  : Logits over categories (cross-entropy / ordinal BCE)
      - Masks    : Binary logits predicting which values were observed

    Args:
        n_num (int): Number of numeric features.
        cat_cardinalities (list[int]): Number of categories per cat feature.
        ord_cardinalities (list[int] | None): Number of levels per ord feature.
        emb_dim (int): Base embedding size (capped at 50).
        hidden_dim (int): Width of FC layers and transformer token dimension.
        z_dim (int): Dimensionality of the latent space.
        nhead (int): Number of attention heads in TransformerBlock.
    """

    def __init__(
        self,
        n_num,
        cat_cardinalities,
        ord_cardinalities=None,
        emb_dim=3,
        hidden_dim=128,
        z_dim=64,
        nhead=8,
    ):
        """
        Architecture Overview:

        1. Input Processing:
            - Numeric: Linear projection from (value + mask) to hidden_dim
            - Categorical: Embedding + mask → projection to hidden_dim
            - Ordinal: Embedding + mask → projection to hidden_dim

        2. Encoder Pipeline:
            - Concatenate all processed features
            - FC layers (enc_in → hidden_dim → hidden_dim)
            - Transformer encoder for feature interactions
            - Split into μ (mean) and logvar (log-variance) for latent space

        3. Decoder Pipeline:
            - FC layers from (z + numeric_mask) to hidden_dim
            - Multi-head reconstruction:
                * Numeric: MSE reconstruction
                * Categorical: Cross-Entropy per variable
                * Ordinal: Cumulative probability loss per variable
                * Masks: Binary Cross-Entropy for missing value prediction

        Args:
            n_num (int): Number of numeric features
            cat_cardinalities (list[int]): Cardinalities for categorical features
            ord_cardinalities (list[int] | None): Cardinalities for ordinal features
            emb_dim (int): Embedding dimension (capped at 50 for efficiency)
            hidden_dim (int): Hidden dimension for all layers
            z_dim (int): Latent space dimension
            nhead (int): Number of attention heads in transformer
        """
        super().__init__()
        self.n_num = n_num
        self.cat_cardinalities = cat_cardinalities
        self.n_cat = len(cat_cardinalities)
        self.n_cat_total = self.n_cat  # Number of categorical features (not classes)

        self.ord_cardinalities = ord_cardinalities or []
        self.n_ord = len(self.ord_cardinalities)
        self.n_ord_total = self.n_ord  # Number of ordinal features (not levels)

        # Embedding tables
        self.embs = nn.ModuleList(
            [nn.Embedding(c + 1, min(50, emb_dim)) for c in cat_cardinalities]
        )
        self.ord_embs = nn.ModuleList(
            [nn.Embedding(c + 1, min(50, emb_dim)) for c in self.ord_cardinalities]
        )

        # Per-feature token projections (→ hidden_dim)

        self.num_token = nn.Linear(2, hidden_dim)
        self.cat_token_proj = nn.ModuleList(
            [nn.Linear(e.embedding_dim + 1, hidden_dim) for e in self.embs]
        )
        self.ord_token_proj = nn.ModuleList(
            [nn.Linear(e.embedding_dim + 1, hidden_dim) for e in self.ord_embs]
        )

        # Encoder: flat concat → FC → Transformer → μ / logvar

        enc_in = (
            n_num * 2  # value + mask
            + sum(e.embedding_dim for e in self.embs)  # cat embeddings
            + self.n_cat  # cat masks
            + sum(e.embedding_dim for e in self.ord_embs)  # ord embeddings
            + self.n_ord  # ord masks
        )

        self.enc = nn.Sequential(
            nn.Linear(enc_in, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        self.transformer = TransformerBlock(
            d_model=hidden_dim, nhead=nhead, num_layers=2
        )

        self.fc_mu = nn.Linear(hidden_dim, z_dim)
        self.fc_logvar = nn.Linear(hidden_dim, z_dim)

        # Decoder: z + mask_num + mask_cat + mask_ord -> FC -> output heads
        dec_in = z_dim + self.n_num + self.n_cat_total + self.n_ord_total
        self.dec_fc = nn.Sequential(
            nn.Linear(dec_in, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # Reconstruction heads
        self.dec_num_mu = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, n_num)
        )

        self.dec_num_logsigma = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, n_num)
        )
        self.dec_cat = nn.ModuleList(
            [nn.Linear(hidden_dim, c + 1) for c in cat_cardinalities]
        )

        self.dec_ord = nn.ModuleList(
            [nn.Linear(hidden_dim, c + 1) for c in (ord_cardinalities or [])]
        )

        # Missing-value mask prediction heads (one logit per feature)
        self.dec_mask_num = nn.Sequential(nn.ReLU(), nn.Linear(hidden_dim, n_num))
        self.dec_mask_cat = nn.ModuleList(
            [nn.Linear(hidden_dim, 1) for _ in cat_cardinalities]
        )
        self.dec_mask_ord = nn.ModuleList(
            [nn.Linear(hidden_dim, 1) for _ in (ord_cardinalities or [])]
        )

    # Encoder
    def encode(self, x_num, x_cat, x_ord, mask_num, mask_cat, mask_ord):
        """Encode mixed-type inputs to latent distribution parameters (μ, logvar).

        Missing values are replaced by a dedicated sentinel embedding/token so
        the encoder always receives a valid input, while the mask tensors tell
        the model which values were actually observed.

        Args:
            x_num (torch.Tensor): Numeric values (B, n_num).
            x_cat (torch.Tensor): Categorical codes (B, n_cat); -1 = missing.
            x_ord (torch.Tensor): Ordinal codes (B, n_ord);    -1 = missing.
            mask_num (torch.Tensor): Numeric presence mask (B, n_num).
            mask_cat (torch.Tensor): Categorical presence mask (B, n_cat).
            mask_ord (torch.Tensor): Ordinal presence mask (B, n_ord).

        Returns:
            tuple[torch.Tensor, torch.Tensor]:
                - mu     : Mean of the approximate posterior q(z|x) (B, z_dim).
                - logvar : Log-variance of q(z|x) (B, z_dim).
        """
        parts = []

        # Numeric: concatenate values and their mask
        if self.n_num > 0:
            parts.append(x_num)
            parts.append(mask_num)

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
        # Sample from posterior using reparameterization
        z = self.reparameterize(mu, logvar)

        # Log probability under posterior q(z|x) = N(mu, diag(exp(logvar)))
        std = torch.exp(0.5 * logvar)
        log_q = Normal(mu, std).log_prob(z).sum(-1)

        # Log probability under prior p(z) = N(prior_mu, L @ L.T)
        dist_p = MultivariateNormal(prior_mu, scale_tril=prior_L)
        log_p = dist_p.log_prob(z)

        # KLD = E_q[log q(z|x) - log p(z)]
        return (log_q - log_p).mean()

    # Decoder helpers
    def _prepare_dec_input(self, z, mask_num, mask_cat, mask_ord):
        """Concatenate z with the numeric presence mask before decoding.

        Providing the mask lets the decoder know which numeric values were
        observed, giving it extra context when reconstructing missing entries.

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

        if self.n_cat_total > 0:
            if mask_cat is None:
                mask_cat = torch.zeros((z.size(0), self.n_cat_total), device=z.device)
            parts.append(mask_cat)

        if self.n_ord_total > 0:
            if mask_ord is None:
                mask_ord = torch.zeros((z.size(0), self.n_ord_total), device=z.device)
            parts.append(mask_ord)

        return torch.cat(parts, dim=1)

    def decode_from_latent(self, z, mask_num=None, mask_cat=None, mask_ord=None):
        """Decode a batch of latent vectors.

        Args:
            z (torch.Tensor): Latent vectors (B, z_dim).
            mask_num (torch.Tensor | None): Numeric presence mask (B, n_num).

        Returns:
            tuple:
                - num_out          : Numeric reconstructions (B, n_num).
                - cat_logits       : List of categorical logit tensors [(B, cᵢ+1)].
                - ord_out          : List of ordinal logit tensors [(B, oᵢ+1)].
                - num_mask_logits  : Numeric mask logits (B, n_num).
                - cat_mask_logits  : List of cat mask logits [(B, 1)].
                - ord_mask_logits  : List of ord mask logits [(B, 1)].
        """
        dec_in = self._prepare_dec_input(z, mask_num, mask_cat, mask_ord)
        h = self.dec_fc(dec_in)
        num_mu = self.dec_num_mu(h)
        num_logsigma = self.dec_num_logsigma(h)
        num_logsigma = torch.clamp(num_logsigma, -5, 5)
        cat_logits = [head(h) for head in self.dec_cat]
        ord_out = [head(h) for head in self.dec_ord]

        num_mask_logits = self.dec_mask_num(h)
        cat_mask_logits = [head(h) for head in self.dec_mask_cat]
        ord_mask_logits = [head(h) for head in self.dec_mask_ord]

        return (
            num_mu,
            num_logsigma,
            cat_logits,
            ord_out,
            num_mask_logits,
            cat_mask_logits,
            ord_mask_logits,
        )

    # Full forward pass
    def forward(self, x_num, x_cat, x_ord, mask_num, mask_cat, mask_ord):
        """Run the complete VAE pipeline: encode → sample → decode.

        Args:
            x_num (torch.Tensor): Numeric values (B, n_num).
            x_cat (torch.Tensor): Categorical codes (B, n_cat); -1 = missing.
            x_ord (torch.Tensor): Ordinal codes (B, n_ord);    -1 = missing.
            mask_num (torch.Tensor): Numeric presence mask (B, n_num).
            mask_cat (torch.Tensor): Categorical presence mask (B, n_cat).
            mask_ord (torch.Tensor): Ordinal presence mask (B, n_ord).

        Returns:
            tuple: All decoder outputs plus the latent distribution parameters:
                num_out, cat_logits, ord_out,
                num_mask_logits, cat_mask_logits, ord_mask_logits,
                mu, logvar
        """

        mu, logvar = self.encode(x_num, x_cat, x_ord, mask_num, mask_cat, mask_ord)
        z = self.reparameterize(mu, logvar)
        (
            num_mu,
            num_logsigma,
            cat_logits,
            ord_out,
            num_mask_logits,
            cat_mask_logits,
            ord_mask_logits,
        ) = self.decode_from_latent(z, mask_num, mask_cat, mask_ord)
        return (
            num_mu,
            num_logsigma,
            cat_logits,
            ord_out,
            num_mask_logits,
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


def vae_loss(
    num_mu,
    num_logsigma,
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
    beta=1.0,
    mask_weight=0.5,
    correlation_weight=0.5,
    target_corr_matrix=None,
    latent_correlation_weight=0.0,
):
    """Compute the total VAE loss for a mixed-type tabular batch.

    The loss is:
        L = rec_num + rec_cat + rec_ord + β·KLD + mask_weight·mask_loss

    where:
      - rec_num   : Masked MSE over numeric features.
      - rec_cat   : Masked cross-entropy per categorical feature, averaged.
      - rec_ord   : Masked cumulative-BCE per ordinal feature, averaged.
      - KLD       : KL divergence  −½ Σ(1 + logvar - μ² - e^logvar).
      - mask_loss : BCE predicting which values were observed (numeric,
                    categorical, ordinal), averaged per group.

    Missing values (mask == 0) are excluded from reconstruction terms so
    the model is not penalised for imputing unobserved data.

    Args:
        num_out (torch.Tensor)         : Numeric reconstructions (B, n_num).
        cat_logits (list[Tensor])      : Categorical logits [(B, cᵢ+1)].
        ord_logits (list[Tensor])      : Ordinal logits [(B, oᵢ+1)].
        num_mask_logits (Tensor)       : Numeric mask predictions (B, n_num).
        cat_mask_logits (list[Tensor]) : Cat. mask logits [(B, 1)].
        ord_mask_logits (list[Tensor]) : Ord. mask logits [(B, 1)].
        x_num (torch.Tensor)           : Target numeric values (B, n_num).
        x_cat (torch.Tensor)           : Target categorical codes (B, n_cat).
        x_ord (torch.Tensor)           : Target ordinal codes (B, n_ord).
        mask_num (torch.Tensor)        : Numeric presence mask (B, n_num).
        mask_cat (torch.Tensor)        : Categorical presence mask (B, n_cat).
        mask_ord (torch.Tensor)        : Ordinal presence mask (B, n_ord).
        mu (torch.Tensor)              : Latent mean (B, z_dim).
        logvar (torch.Tensor)          : Latent log-variance (B, z_dim).
        cat_cardinalities (list[int])  : Number of classes per cat. feature.
        ord_cardinalities (list[int])  : Number of levels per ord. feature.
        beta (float)                   : Weight on the KL divergence term.
        mask_weight (float)            : Weight on the mask prediction loss.

    Returns:
        tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
            total_loss, rec_num, rec_cat, rec_ord, kld, mask_loss
    """

    device = mu.device

    # Numeric reconstruction (masked MSE)
    rec_num = torch.tensor(0.0, device=device)

    if x_num.numel() > 0:
        sigma = torch.exp(num_logsigma)

        # stabilité numérique
        sigma = torch.clamp(sigma, min=1e-4, max=1e4)

        nll = ((x_num - num_mu) ** 2) / (2 * sigma**2) + num_logsigma

        rec_num = (nll * mask_num).sum() / (mask_num.sum() + 1e-8)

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

    # Variables numériques - seulement si elles existent
    if num_mask_logits is not None and mask_num is not None and mask_num.numel() > 0:
        # BCE standard pour les continues (signal maintenant cohérent)
        num_mask_loss = F.binary_cross_entropy_with_logits(
            num_mask_logits.squeeze(-1), mask_num
        )
        mask_loss += num_mask_loss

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

    # Calculer la perte totale en évitant les NaN
    total_loss = torch.tensor(0.0, device=device)

    # Ajouter chaque composante si elle est valide
    if x_num.numel() > 0 and num_mu.numel() > 0 and num_logsigma.numel() > 0:
        total_loss += rec_num
    if len(cat_logits) > 0:
        total_loss += rec_cat
    if len(ord_logits) > 0:
        total_loss += rec_ord

    # Ajouter KLD et mask_loss avec vérification NaN
    if not torch.isnan(kld):
        total_loss += beta * kld
    else:
        print("Warning: KLD is NaN, skipping")

    if not torch.isnan(mask_loss):
        total_loss += mask_weight * mask_loss
    else:
        print("Warning: mask_loss is NaN, skipping")

    # Correlation penalty to reduce over-correlation in decoder
    corr_loss = torch.tensor(0.0, device=device)
    if correlation_weight > 0 and num_mu is not None and num_mu.numel() > 0:
        # Only apply if we have enough samples in the batch
        if num_mu.shape[0] >= 10 and num_mu.shape[1] >= 2:
            # Center the decoded numeric data
            num_centered = num_mu - num_mu.mean(dim=0, keepdim=True)
            num_std = num_mu.std(dim=0, keepdim=True) + 1e-8
            num_normalized = num_centered / num_std

            # Compute correlation matrix of decoded data
            batch_corr = torch.mm(num_normalized.t(), num_normalized) / (
                num_mu.shape[0] - 1
            )

            if target_corr_matrix is not None:
                # Penalize deviation from target correlation structure
                corr_loss = torch.mean((batch_corr - target_corr_matrix) ** 2)
            else:
                # Penalize excessive correlations (encourage decorrelation)
                # Only penalize off-diagonal elements
                n_features = batch_corr.shape[0]
                mask = 1.0 - torch.eye(n_features, device=device)
                corr_loss = torch.mean((batch_corr * mask) ** 2)

    if not torch.isnan(corr_loss) and correlation_weight > 0:
        total_loss += correlation_weight * corr_loss

    # Latent correlation penalty to preserve covariance structure in latent space
    latent_corr_loss = torch.tensor(0.0, device=device)
    if latent_correlation_weight > 0 and mu is not None and mu.numel() > 0:
        if mu.shape[0] >= 10 and mu.shape[1] >= 2:
            # Center the latent means
            mu_centered = mu - mu.mean(dim=0, keepdim=True)
            mu_std = mu.std(dim=0, keepdim=True) + 1e-8
            mu_normalized = mu_centered / mu_std

            # Compute correlation matrix of latent means
            batch_latent_corr = torch.mm(mu_normalized.t(), mu_normalized) / (
                mu.shape[0] - 1
            )

            # For latent space, encourage decorrelation (off-diagonal elements → 0)
            # This helps preserve information by preventing redundancy in latent dimensions
            n_features = batch_latent_corr.shape[0]
            mask = 1.0 - torch.eye(n_features, device=device)
            latent_corr_loss = torch.mean((batch_latent_corr * mask) ** 2)

    if not torch.isnan(latent_corr_loss) and latent_correlation_weight > 0:
        total_loss += latent_correlation_weight * latent_corr_loss

    # Vérification finale
    if torch.isnan(total_loss):
        print("Warning: total_loss is NaN, setting to 0")
        total_loss = torch.tensor(0.0, device=device)

    return (
        total_loss,
        rec_num,
        rec_cat,
        rec_ord,
        kld,
        mask_loss,
        corr_loss,
        latent_corr_loss,
    )


# ---------------------------------------------------------------------------
# 5. Training pipeline
# ---------------------------------------------------------------------------


def train_vae(
    X_num,
    X_cat,
    X_ord,
    cat_cardinalities,
    ord_cardinalities,
    out_prefix="vae_out",
    batch_size=64,
    epochs=40,
    z_dim=64,
    val_ratio=0.2,
    patience=8,
    beta_init=0.1,
    beta_min=0.0,
    beta_max=0.5,
    target_kld=2.0,
    Kp=0.01,
    Ki=0.001,
    hidden_dim=64,
    nhead=8,
    emb_dim=3,
    device="cuda" if torch.cuda.is_available() else "cpu",
    correlation_weight=0.3,
    latent_correlation_weight=0.0,
):
    """Train a TabVAE with adaptive β scheduling via a PI controller.

    Training uses early stopping: if validation loss does not improve for
    `patience` epochs the loop exits and the best checkpoint is reloaded.

    Args:
        X_num (np.ndarray): Numeric data (N, n_num).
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
        hidden_dim (int): Hidden layer width.
        nhead (int): Number of transformer attention heads.
        emb_dim (int): Base embedding dimension for cat/ord features.
        device (str): Torch device string ("cuda" or "cpu").

    Returns:
        nn.Module: Trained TabVAE loaded with the best validation checkpoint.
    """

    # Dataset and DataLoaders
    full_ds = TabularDataset(X_num, X_cat, X_ord)
    val_size = int(len(full_ds) * val_ratio)
    train_size = len(full_ds) - val_size
    train_ds, val_ds = random_split(full_ds, [train_size, val_size])

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    # Model and optimiser
    model = TabVAE(
        n_num=X_num.shape[1] if X_num is not None else 0,
        cat_cardinalities=cat_cardinalities,
        ord_cardinalities=ord_cardinalities,
        emb_dim=emb_dim,
        z_dim=z_dim,
        hidden_dim=hidden_dim,
        nhead=nhead,
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-6)

    # Compute target correlation matrix from real data for correlation penalty
    target_corr_matrix = None
    if correlation_weight > 0 and X_num is not None and X_num.shape[1] > 1:
        print(f"[INFO] Computing target correlation matrix from real data...")
        # Compute correlation matrix of real numeric data, handling NaN via pairwise complete observations
        df_num = pd.DataFrame(X_num)
        target_corr_np = df_num.corr().values
        # Replace any remaining NaN with 0 (no correlation)
        target_corr_np = np.nan_to_num(target_corr_np, nan=0.0)
        target_corr_matrix = torch.from_numpy(target_corr_np).float().to(device)
        print(f"[INFO] Target correlation matrix shape: {target_corr_matrix.shape}")
        print(
            f"[INFO] Mean correlation (off-diagonal): {np.abs(target_corr_np[np.triu_indices_from(target_corr_np, k=1)]).mean():.4f}"
        )

    # Training state
    best_val_loss = float("inf")
    best_epoch = 0
    best_rec_num = 0.0
    best_rec_cat = 0.0
    best_rec_ord = 0.0
    wait = 0
    # COMMENTÉ : PI controller initialisation
    beta = beta_init
    I_term = 0.0

    # Beta fixe pour VAE classique
    # beta = 0.25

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

    for epoch in range(epochs):
        # Training pass
        model.train()
        train_loss = 0.0
        train_samples = 0
        epoch_kld = 0.0
        kld_batches = 0
        epoch_rec_num = 0.0
        epoch_rec_cat = 0.0
        epoch_rec_ord = 0.0

        for x_num, x_cat, x_ord, mask_num, mask_cat, mask_ord in train_dl:
            x_num = x_num.to(device)
            x_cat = x_cat.to(device)
            x_ord = x_ord.to(device)
            mask_num = mask_num.to(device)
            mask_cat = mask_cat.to(device)
            mask_ord = mask_ord.to(device)
            bs = x_num.shape[0]

            (
                num_mu,
                num_logsigma,
                cat_logits,
                ord_logits,
                num_mask_logits,
                cat_mask_logits,
                ord_mask_logits,
                mu,
                logvar,
            ) = model(x_num, x_cat, x_ord, mask_num, mask_cat, mask_ord)

            loss, rn, rc, ro, kld, mask_loss, corr_loss, latent_corr_loss = vae_loss(
                num_mu,
                num_logsigma,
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
                correlation_weight=correlation_weight,
                target_corr_matrix=target_corr_matrix,
                latent_correlation_weight=latent_correlation_weight,
            )

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            train_loss += loss.item() * bs
            train_samples += bs
            epoch_kld += kld.item()
            kld_batches += 1
            epoch_rec_num += rn.item() * bs
            epoch_rec_cat += rc.item() * bs
            epoch_rec_ord += ro.item() * bs

        epoch_kld /= kld_batches
        train_loss /= train_samples
        epoch_rec_num /= train_samples
        epoch_rec_cat /= train_samples
        epoch_rec_ord /= train_samples

        # PI controller avec saturation pour les 10 dernières epochs
        # COMMENTÉ : On utilise beta fixe à 0.2 pour tester le VAE classique
        if epoch >= epochs - 10:
            # Saturer le beta pour les 10 dernières epochs
            pass  # beta ne change plus
        else:
            e = target_kld - epoch_kld
            P_term = Kp * e
            if beta_min <= beta <= beta_max:
                I_term += Ki * e
            beta = beta_min + P_term + I_term
            beta = float(np.clip(beta, beta_min, beta_max))

        # Beta fixe pour VAE classique
        # beta = 0.2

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
                x_cat = x_cat.to(device)
                x_ord = x_ord.to(device)
                mask_num = mask_num.to(device)
                mask_cat = mask_cat.to(device)
                mask_ord = mask_ord.to(device)
                bs = x_num.shape[0]

                (
                    num_mu,
                    num_logsigma,
                    cat_logits,
                    ord_logits,
                    num_mask_logits,
                    cat_mask_logits,
                    ord_mask_logits,
                    mu,
                    logvar,
                ) = model(x_num, x_cat, x_ord, mask_num, mask_cat, mask_ord)

                mu_vals.append(mu.cpu().numpy())

                (
                    loss,
                    rn_val,
                    rc_val,
                    ro_val,
                    kld_val,
                    mask_loss_val,
                    corr_loss_val,
                    latent_corr_loss_val,
                ) = vae_loss(
                    num_mu,
                    num_logsigma,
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
                    correlation_weight=correlation_weight,
                    target_corr_matrix=target_corr_matrix,
                    latent_correlation_weight=latent_correlation_weight,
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

        print(
            f"Epoch {epoch+1}/{epochs} | KLD={epoch_kld:.4f} | train={train_loss:.4f} | val={val_loss:.4f} | rec_num={epoch_rec_num:.4f} | rec_cat={epoch_rec_cat:.4f} | rec_ord={epoch_rec_ord:.4f} | latent_var={latent_variance:.4f} | latent_indep={latent_independence:.4f}"
        )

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
                print("Early stopping triggered")
                break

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
    X_cat,
    X_ord,
    out_file="latents.npy",
    device="cuda" if torch.cuda.is_available() else "cpu",
    use_probabilistic_masks=True,  # Nouveau paramètre
):
    """Encode the entire dataset with a trained TabVAE and save the latents.

    Runs the encoder in inference mode so the latent representations are
    deterministic and reproducible.

    Args:
        model (nn.Module): Trained TabVAE.
        X_num (np.ndarray | None): Numeric data (N, n_num).
        X_cat (np.ndarray | None): Categorical data (N, n_cat); -1 = missing.
        X_ord (np.ndarray | None): Ordinal data (N, n_ord); -1 = missing.
        out_file (str): Path where the (N, z_dim) array will be saved (.npy).
        device (str): Inference device ("cuda" or "cpu").

    Raises:
        ValueError: If all three input arrays are None.
    """

    model.eval()
    with torch.no_grad():

        if X_num is not None:
            N = X_num.shape[0]
        elif X_cat is not None:
            N = X_cat.shape[0]
        elif X_ord is not None:
            N = X_ord.shape[0]
        else:
            raise ValueError("All entries are None")

        if X_num is not None:

            mask_num = (~np.isnan(X_num)).astype(np.float32)
            X_num = np.nan_to_num(X_num, nan=0.0)

            X_num_t = torch.from_numpy(X_num.astype(np.float32)).to(device)

            mask_num_t = torch.from_numpy(mask_num).to(device)

        else:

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

        mu, logvar = model.encode(
            X_num_t, X_cat_t, X_ord_t, mask_num_t, mask_cat_t, mask_ord_t
        )
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std

        np.save(out_file, z.cpu().numpy())
