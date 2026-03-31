"""scripts/vae_tabular.py

Intent:
    Minimal tabular VAE implementation used by `scripts/prepare_latents.py` to
    encode mixed-type tabular data into continuous latent vectors.

Outputs:
    - Model checkpoint: `<out_prefix>_vae.pth`
    - Encoded latents: `latents.npy` (or provided output file)

Notes:
    This is intentionally lightweight and self-contained.
"""

# Requires: torch, numpy, pandas, scikit-learn
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
from torch.utils.data import random_split
import pandas as pd


class TransformerBlock(nn.Module):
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


class TabularDataset(Dataset):
    """Torch Dataset wrapping numeric and categorical arrays."""

    def __init__(self, X_num, X_cat, X_ord):
        # X_num: numpy float32 (N, n_num)
        # X_cat: list of numpy int arrays [(N,), ...] or numpy int array (N, n_cat)
        # X_ord: numpy int array (N, n_ord)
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

        if self.X_num is not None:
            return self.X_num.shape[0]

        if self.X_cat is not None:
            return self.X_cat.shape[0]

        if self.X_ord is not None:
            return self.X_ord.shape[0]

        raise ValueError("Dataset vide")

    def __getitem__(self, idx):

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


class TabVAE(nn.Module):
    """VAE model for mixed-type tabular data."""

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
        super().__init__()
        self.n_num = n_num
        self.cat_cardinalities = cat_cardinalities
        self.n_cat = len(cat_cardinalities)

        self.ord_cardinalities = ord_cardinalities or []
        self.n_ord = len(self.ord_cardinalities)

        self.ord_embs = nn.ModuleList(
            [nn.Embedding(c + 1, min(50, emb_dim)) for c in self.ord_cardinalities]
        )

        self.transformer = TransformerBlock(
            d_model=hidden_dim, nhead=nhead, num_layers=2
        )

        self.embs = nn.ModuleList(
            [nn.Embedding(c + 1, min(50, emb_dim)) for c in cat_cardinalities]
        )

        self.num_token = nn.Linear(2, hidden_dim)
        self.cat_token_proj = nn.ModuleList(
            [nn.Linear(e.embedding_dim + 1, hidden_dim) for e in self.embs]
        )
        self.ord_token_proj = nn.ModuleList(
            [nn.Linear(e.embedding_dim + 1, hidden_dim) for e in self.ord_embs]
        )

        enc_in = (
            n_num * 2
            + sum(e.embedding_dim for e in self.embs)
            + self.n_cat
            + sum(e.embedding_dim for e in self.ord_embs)
            + self.n_ord
        )

        self.enc = nn.Sequential(
            nn.Linear(enc_in, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        self.fc_mu = nn.Linear(hidden_dim, z_dim)
        self.fc_logvar = nn.Linear(hidden_dim, z_dim)

        dec_in = z_dim + self.n_num
        self.dec_fc = nn.Sequential(
            nn.Linear(dec_in, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        self.dec_num = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, n_num)
        )
        self.dec_cat = nn.ModuleList(
            [nn.Linear(hidden_dim, c + 1) for c in cat_cardinalities]
        )

        self.dec_ord = nn.ModuleList(
            [nn.Linear(hidden_dim, c + 1) for c in (ord_cardinalities or [])]
        )

        self.dec_mask_num = nn.Sequential(nn.ReLU(), nn.Linear(hidden_dim, n_num))
        self.dec_mask_cat = nn.ModuleList(
            [nn.Linear(hidden_dim, 1) for _ in cat_cardinalities]
        )
        self.dec_mask_ord = nn.ModuleList(
            [nn.Linear(hidden_dim, 1) for _ in (ord_cardinalities or [])]
        )

    def encode(self, x_num, x_cat, x_ord, mask_num, mask_cat, mask_ord):
        parts = []
        if self.n_num > 0:
            parts.append(x_num)
            parts.append(mask_num)

        if self.n_cat > 0:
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

        x = torch.cat(parts, dim=1)
        h = self.enc(x)
        h = h.unsqueeze(1)
        h = self.transformer(h)
        h = h.squeeze(1)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def _prepare_dec_input(self, z, mask_num):
        if self.n_num > 0:
            if mask_num is None:
                mask_num = torch.zeros((z.size(0), self.n_num), device=z.device)
            return torch.cat([z, mask_num], dim=1)
        return z

    def decode_from_latent(self, z, mask_num=None):
        dec_in = self._prepare_dec_input(z, mask_num)
        h = self.dec_fc(dec_in)
        num_out = self.dec_num(h)
        cat_logits = [head(h) for head in self.dec_cat]
        ord_out = [head(h) for head in self.dec_ord]

        num_mask_logits = self.dec_mask_num(h)
        cat_mask_logits = [head(h) for head in self.dec_mask_cat]
        ord_mask_logits = [head(h) for head in self.dec_mask_ord]

        return (
            num_out,
            cat_logits,
            ord_out,
            num_mask_logits,
            cat_mask_logits,
            ord_mask_logits,
        )

    def forward(self, x_num, x_cat, x_ord, mask_num, mask_cat, mask_ord):

        mu, logvar = self.encode(x_num, x_cat, x_ord, mask_num, mask_cat, mask_ord)
        z = self.reparameterize(mu, logvar)
        (
            num_out,
            cat_logits,
            ord_out,
            num_mask_logits,
            cat_mask_logits,
            ord_mask_logits,
        ) = self.decode_from_latent(z, mask_num)
        return (
            num_out,
            cat_logits,
            ord_out,
            num_mask_logits,
            cat_mask_logits,
            ord_mask_logits,
            mu,
            logvar,
        )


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
    beta=1.0,
    mask_weight=0.5,
):

    device = mu.device
    rec_num = torch.tensor(0.0, device=device)

    if x_num.numel() > 0 and num_out.numel() > 0:
        mse = (num_out - x_num) ** 2
        rec_num = (mse * mask_num).sum() / (mask_num.sum() + 1e-8)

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

    kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

    mask_loss = torch.tensor(0.0, device=device)

    if (
        num_mask_logits is not None
        and mask_num is not None
        and mask_num.numel() > 0
        and num_mask_logits.numel() > 0
    ):
        mask_bce = F.binary_cross_entropy_with_logits(num_mask_logits, mask_num)
        mask_loss += mask_bce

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

    total_loss = rec_num + rec_cat + rec_ord + beta * kld + mask_weight * mask_loss
    return total_loss, rec_num, rec_cat, rec_ord, kld, mask_loss


def ordinal_loss(logits, targets, mask):
    B, C = logits.shape

    # Cumulative probabilities P(y <= k) pour k = 0..C-2
    cum_probs = torch.cumsum(F.softmax(logits, dim=1), dim=1)[:, :-1]  # (B, C-1)

    # Pour chaque seuil k : label binaire = 1 si target <= k
    k = torch.arange(C - 1, device=logits.device).unsqueeze(0)  # (1, C-1)
    targets_exp = targets.unsqueeze(1).float()  # (B, 1)
    binary_labels = (targets_exp <= k).float()  # (B, C-1)

    # BCE sur chaque seuil
    eps = 1e-6
    cum_probs = cum_probs.clamp(eps, 1 - eps)
    bce = -(
        binary_labels * torch.log(cum_probs)
        + (1 - binary_labels) * torch.log(1 - cum_probs)
    )  # (B, C-1)

    # Moyenne sur les seuils, masquée
    loss = bce.mean(dim=1)  # (B,)
    loss = loss * mask
    return loss.sum() / (mask.sum() + 1e-8)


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
):

    full_ds = TabularDataset(X_num, X_cat, X_ord)
    val_size = int(len(full_ds) * val_ratio)
    train_size = len(full_ds) - val_size
    train_ds, val_ds = random_split(full_ds, [train_size, val_size])

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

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

    best_val_loss = float("inf")
    wait = 0
    beta = beta_init
    I_term = 0.0

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_samples = 0
        epoch_kld = 0.0
        kld_batches = 0

        for x_num, x_cat, x_ord, mask_num, mask_cat, mask_ord in train_dl:
            x_num = x_num.to(device)
            x_cat = x_cat.to(device)
            x_ord = x_ord.to(device)
            mask_num = mask_num.to(device)
            mask_cat = mask_cat.to(device)
            mask_ord = mask_ord.to(device)
            bs = x_num.shape[0]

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

            loss, rn, rc, ro, kld, mask_loss = vae_loss(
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
            )

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            train_loss += loss.item() * bs
            train_samples += bs
            epoch_kld += kld.item()
            kld_batches += 1

        epoch_kld /= kld_batches
        train_loss /= train_samples

        e = target_kld - epoch_kld
        P_term = Kp * e
        if beta_min <= beta <= beta_max:
            I_term += Ki * e
        beta = beta_min + P_term + I_term
        beta = float(np.clip(beta, beta_min, beta_max))

        model.eval()
        val_loss = 0.0
        val_samples = 0
        mu_vals = []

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

                loss, rn_val, rc_val, ro_val, kld_val, mask_loss_val = vae_loss(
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
                )

                val_loss += loss.item() * bs
                val_samples += bs

        val_loss /= val_samples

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

        print(
            f"Epoch {epoch+1}/{epochs} | beta={beta:.5f} | KLD={epoch_kld:.4f} | "
            f"train={train_loss:.4f} | val={val_loss:.4f} | "
            f"latent_var={latent_variance:.4f} | latent_indep={latent_independence:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            wait = 0
            torch.save(model.state_dict(), f"{out_prefix}_vae.pth")
        else:
            wait += 1
            if wait >= patience:
                print("Early stopping triggered")
                break

    model.load_state_dict(torch.load(f"{out_prefix}_vae.pth"))
    print(f"Best epoch: {best_epoch+1}")
    return model


def encode_dataset_and_save(
    model,
    X_num,
    X_cat,
    X_ord,
    out_file="latents.npy",
    device="cuda" if torch.cuda.is_available() else "cpu",
):
    """


    Args:
        model (_type_): _description_
        X_num (_type_): _description_
        X_cat (_type_): _description_
        X_ord (_type_): _description_
        out_file (str, optional): _description_. Defaults to "latents.npy".
        device (str, optional): _description_. Defaults to "cuda"iftorch.cuda.is_available()else"cpu".

    Raises:
        ValueError: _description_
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
            raise ValueError("Toutes les entrées sont None")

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

        mu, _ = model.encode(
            X_num_t, X_cat_t, X_ord_t, mask_num_t, mask_cat_t, mask_ord_t
        )

        np.save(out_file, mu.cpu().numpy())
