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

        z_cat_enriched = self.norm_cat(z_cat + z_cat_out)
        z_cont_enriched = self.norm_cont(z_cont + z_cont_out)

        return z_cat_enriched, z_cont_enriched

    def compute_loss(self, z_cat, z_cont, z_cat_e, z_cont_e):
        mse = nn.functional.mse_loss

        # 1. Prédiction croisée (signal principal)
        loss_cross = mse(self.cat_predicts_cont(z_cat_e), z_cont) + mse(
            self.cont_predicts_cat(z_cont_e), z_cat
        )

        # 2. Barlow Twins
        N, D = z_cat_e.shape
        z_a = (z_cat_e - z_cat_e.mean(0)) / (z_cat_e.std(0) + 1e-6)
        z_b = (z_cont_e - z_cont_e.mean(0)) / (z_cont_e.std(0) + 1e-6)
        # Matrice de corrélation croisée (D_cat × D_cont)
        C = (z_a.T @ z_b) / N
        loss_bt = (C.pow(2)).sum()  # tout → 0 sauf diag impossible ici, donc tout → 0

        # 3. Reconstruction légère (régularisation)
        loss_recon = mse(z_cat_e, z_cat) + mse(z_cont_e, z_cont)

        return loss_cross + 0.01 * loss_bt + 0.05 * loss_recon


CrossAttentionFusion = LatentFusion
