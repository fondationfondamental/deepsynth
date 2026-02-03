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

# save as vae_tabular.py
# Requires: torch, numpy, pandas, scikit-learn
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np

# ---------- Simple dataset wrapper -------------
class TabularDataset(Dataset):
    """Torch Dataset wrapping numeric and categorical arrays."""

    def __init__(self, X_num: np.ndarray, X_cat: np.ndarray):
        # X_num: numpy float32 (N, n_num)
        # X_cat: list of numpy int arrays [(N,), ...] or numpy int array (N, n_cat)
        self.X_num = X_num.astype(np.float32) if X_num is not None else None
        if isinstance(X_cat, np.ndarray):
            self.X_cat = X_cat.astype(np.int64)
        else:
            self.X_cat = None if X_cat is None else np.stack(X_cat, axis=1).astype(np.int64)

    def __len__(self) -> int:
        return self.X_num.shape[0] if self.X_num is not None else self.X_cat.shape[0]

    def __getitem__(self, idx: int):
        num = torch.from_numpy(self.X_num[idx]) if self.X_num is not None else torch.empty(0)
        cat = torch.from_numpy(self.X_cat[idx]) if self.X_cat is not None else torch.empty(0, dtype=torch.int64)
        return num, cat

# ---------- VAE model for mixed inputs -------------
class TabVAE(nn.Module):
    """VAE model for mixed-type tabular data."""

    def __init__(self, n_num: int, cat_cardinalities: list, emb_dim: int = 8, hidden_dim: int = 256, z_dim: int = 64):
        super().__init__()
        self.n_num = n_num
        self.cat_cardinalities = cat_cardinalities
        self.n_cat = len(cat_cardinalities)

        # embeddings for each categorical feature
        self.embs = nn.ModuleList([nn.Embedding(c, min(50, emb_dim)) for c in cat_cardinalities])

        # encoder: map numeric + concatenated cat-embeddings -> hidden -> mu/logvar
        enc_in = n_num + sum(e.embedding_dim for e in self.embs)
        self.enc = nn.Sequential(
            nn.Linear(enc_in, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        self.fc_mu = nn.Linear(hidden_dim, z_dim)
        self.fc_logvar = nn.Linear(hidden_dim, z_dim)

        # decoder: map z -> reconstruct nums and cat logits
        self.dec_fc = nn.Sequential(
            nn.Linear(z_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        self.dec_num = nn.Linear(hidden_dim, n_num)   # predict numeric outputs (raw)
        # categorical heads: a linear producing logits for each categorical feature
        self.dec_cat = nn.ModuleList([nn.Linear(hidden_dim, c) for c in cat_cardinalities])

    def encode(self, x_num, x_cat):
        if self.n_cat > 0:
            e = [emb(x_cat[:,i]) for i,emb in enumerate(self.embs)]
            e = torch.cat(e, dim=1)
            x = torch.cat([x_num, e], dim=1)
        else:
            x = x_num
        h = self.enc(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5*logvar)
        eps = torch.randn_like(std)
        return mu + eps*std

    def decode(self, z):
        h = self.dec_fc(z)
        num_out = self.dec_num(h)
        cat_logits = [head(h) for head in self.dec_cat]  # list of (batch, cardinality)
        return num_out, cat_logits

    def forward(self, x_num, x_cat):
        mu, logvar = self.encode(x_num, x_cat)
        z = self.reparameterize(mu, logvar)
        num_out, cat_logits = self.decode(z)
        return num_out, cat_logits, mu, logvar

# ---------- Loss helpers ----------
def vae_loss(num_out, cat_logits, x_num, x_cat, mu, logvar, num_scale=1.0):
    # reconstruction numeric: MSE
    rec_num = F.mse_loss(num_out, x_num, reduction='mean') if x_num.numel()>0 else 0.0
    # categorical CE: average over features
    rec_cat = 0.0
    if len(cat_logits)>0:
        ce = 0.0
        for i,logits in enumerate(cat_logits):
            ce += F.cross_entropy(logits, x_cat[:,i])
        rec_cat = ce / len(cat_logits)
    # KL
    kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return num_scale*rec_num + rec_cat + 1e-3 * kld, rec_num.detach(), rec_cat.detach(), kld.detach()

# ---------- Training snippet ----------
def train_vae(X_num, X_cat, cat_cardinalities, out_prefix="vae_out",
              batch_size=128, epochs=20, z_dim=64, device='cuda' if torch.cuda.is_available() else 'cpu'):
    """Train a small VAE and save its weights to `<out_prefix>_vae.pth`."""
    ds = TabularDataset(X_num, X_cat)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)
    model = TabVAE(n_num=X_num.shape[1] if X_num is not None else 0,
                   cat_cardinalities=cat_cardinalities, z_dim=z_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-6)
    for epoch in range(epochs):
        model.train()
        total=0.0
        for x_num, x_cat in dl:
            x_num = x_num.to(device)
            x_cat = x_cat.to(device) if x_cat.numel()>0 else torch.empty((x_num.size(0),0),dtype=torch.int64,device=device)
            num_out, cat_logits, mu, logvar = model(x_num, x_cat)
            loss, rn, rc, kld = vae_loss(num_out, cat_logits, x_num, x_cat, mu, logvar)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        print(f"Epoch {epoch+1}/{epochs} loss={total/len(dl):.4f} (rec_num={rn:.4f} rec_cat={rc:.4f} kld={kld:.4f})")
    # save model and return it
    torch.save(model.state_dict(), f"{out_prefix}_vae.pth")
    return model

# ---------- Encode dataset to save latents ----------
def encode_dataset_and_save(model, X_num, X_cat, out_file="latents.npy", device='cuda' if torch.cuda.is_available() else 'cpu'):
    """Encode a dataset into latent vectors (mu) and save them as a `.npy` file."""
    model.eval()
    with torch.no_grad():
        X_num_t = torch.from_numpy(X_num.astype(np.float32)).to(device)
        X_cat_t = torch.from_numpy(X_cat.astype(np.int64)).to(device) if X_cat is not None else torch.empty((X_num.shape[0],0),dtype=torch.int64,device=device)
        mu, logvar = model.encode(X_num_t, X_cat_t)
        # use mu (deterministic encoding) or sample z = mu + eps*std
        z = mu.cpu().numpy()
        np.save(out_file, z)
    print("Saved latents to", out_file)
