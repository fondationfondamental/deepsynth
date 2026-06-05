"""
Module de fusion latente pour combiner catégoriel et continu.

La fusion MLP permet d'apprendre des interactions non-linéaires entre
les espaces latents catégoriels et continus avant la concaténation pour la diffusion.

Architecture:
    z_joint = MLP(concat(z_cat, z_cont))
    z_cat'  = z_joint[:, :d_cat]
    z_cont' = z_joint[:, d_cat:]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LatentFusion(nn.Module):
    def __init__(self, d_cat, d_cont, hidden_dim=128, dropout=0.1):
        super().__init__()
        self.d_cat = d_cat
        self.d_cont = d_cont

        # Réseau de fusion principal (inchangé)
        self.fusion = nn.Sequential(
            nn.Linear(d_cat + d_cont, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_cat + d_cont),
        )
        self.norm_cat = nn.LayerNorm(d_cat)
        self.norm_cont = nn.LayerNorm(d_cont)

        # têtes de prédiction croisée
        self.cat_predicts_cont = nn.Linear(d_cat, d_cont)
        self.cont_predicts_cat = nn.Linear(d_cont, d_cat)

    def forward(self, z_cat, z_cont):
        z_joint = torch.cat([z_cat, z_cont], dim=1)
        z_fused = self.fusion(z_joint)

        z_cat_out = z_fused[:, : self.d_cat]
        z_cont_out = z_fused[:, self.d_cat :]

        z_cat_enriched = z_cat + z_cat_out
        z_cont_enriched = z_cont + z_cont_out

        return z_cat_enriched, z_cont_enriched

    def compute_loss(
        self,
        z_cat,
        z_cont,
        z_cat_e,
        z_cont_e,
        cat_model=None,
        cont_model=None,
        cat_denorm=None,
        cont_denorm=None,
    ):
        B = z_cat.shape[0]

        # 1. Primary: keep enriched latents close to originals so frozen decoders
        #    still receive inputs similar to their training distribution
        loss_recon = F.mse_loss(z_cat_e, z_cat) + F.mse_loss(z_cont_e, z_cont)

        if cat_model is None or cont_model is None:
            # Proxy fallback when decoders are not available
            loss_proxy = F.mse_loss(
                self.cat_predicts_cont(z_cat_e), z_cont
            ) + F.mse_loss(self.cont_predicts_cat(z_cont_e), z_cat)
            return loss_recon + 0.1 * loss_proxy

        # 2. Denormalize before decoding (VAE decoders expect original distribution)
        z_cat_dec = z_cat_e
        z_cont_dec = z_cont_e
        if cat_denorm is not None:
            mean, std = cat_denorm
            z_cat_dec = z_cat_e * std + mean
        if cont_denorm is not None:
            mean, std = cont_denorm
            z_cont_dec = z_cont_e * std + mean

        # 3. Decode enriched latents through frozen VAEs
        # Continuous: z_cont_dec → num_mu  [B, n_num]
        cont_out = cont_model.decode_from_latent(z_cont_dec)
        x_cont = cont_out[0]  # num_mu

        # Cat/Ord: z_cat_dec → soft expected values  [B, n_cat + n_ord]
        cat_out = cat_model.decode_from_latent(z_cat_dec)
        cat_logits = cat_out[2]  # list of [B, c+1] per categorical variable
        ord_logits = cat_out[3]  # list of [B, c]   per ordinal variable

        parts = []
        for l in cat_logits:
            if l.dim() < 2 or l.shape[1] == 0:
                continue
            # Expected class index (soft argmax)
            idx = torch.arange(l.shape[1], dtype=l.dtype, device=l.device)
            parts.append((F.softmax(l, dim=1) * idx).sum(1, keepdim=True))
        for l in ord_logits:
            if l.dim() < 2 or l.shape[1] == 0:
                continue
            # Expected rank = Σ P(Y > k) = Σ sigmoid(cumulative logits)
            parts.append(torch.sigmoid(l).sum(1, keepdim=True))

        if not parts:
            return loss_recon

        x_cat = torch.cat(parts, dim=1)  # [B, n_cat + n_ord]

        # 4. Cross-correlation loss: maximize |Pearson(x_cat_i, x_cont_j)|
        #    This directly optimises the cross-modal correlation structure that
        #    the decoder pipeline needs to reproduce.
        x_cat_n = (x_cat - x_cat.mean(0)) / (x_cat.std(0) + 1e-8)
        x_cont_n = (x_cont - x_cont.mean(0)) / (x_cont.std(0) + 1e-8)

        C = torch.mm(x_cat_n.T, x_cont_n) / B  # [n_cat+n_ord, n_cont]
        loss_corr = -C.abs().mean()  # maximise absolute cross-correlation

        return loss_recon + 0.15 * loss_corr


CrossAttentionFusion = LatentFusion
