"""
Module de cross-attention pour enrichir les latents catégoriels et continus.

La cross-attention permet à chaque espace latent (cat/ord et continue) de s'enrichir
mutuellement avant la concaténation pour la diffusion.

Architecture:
    z_cat'  = CrossAttn(Q=z_cat,  K=z_cont, V=z_cont)
    z_cont' = CrossAttn(Q=z_cont, K=z_cat,  V=z_cat)
    z_joint = concat(z_cat', z_cont')
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossAttentionFusion(nn.Module):
    """
    Module de cross-attention pour fusionner deux espaces latents.

    Args:
        d_cat (int): Dimension de l'espace latent catégoriel
        d_cont (int): Dimension de l'espace latent continu
        d_model (int): Dimension de l'espace d'attention (par défaut: max(d_cat, d_cont))
        nhead (int): Nombre de têtes d'attention (par défaut: 8 ou 16)
        dropout (float): Taux de dropout (par défaut: 0.1)
    """

    def __init__(
        self,
        d_cat: int,
        d_cont: int,
        d_model: int = None,
        nhead: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.d_cat = d_cat
        self.d_cont = d_cont

        if d_model is None:
            d_model = max(d_cat, d_cont)

        # S'assurer que d_model est divisible par nhead
        if d_model % nhead != 0:
            d_model = ((d_model // nhead) + 1) * nhead

        self.d_model = d_model
        self.nhead = nhead

        # Projections pour aligner les dimensions
        self.proj_cat_to_model = nn.Linear(d_cat, d_model)
        self.proj_cont_to_model = nn.Linear(d_cont, d_model)

        # Cross-attention
        # Q vient de cat, K et V viennent de cont
        self.cross_attn_cat = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=nhead, dropout=dropout, batch_first=True
        )

        # Cross-attention
        # Q vient de cont, K et V viennent de cat
        self.cross_attn_cont = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=nhead, dropout=dropout, batch_first=True
        )

        self.proj_model_to_cat = nn.Linear(d_model, d_cat)
        self.proj_model_to_cont = nn.Linear(d_model, d_cont)

        self.norm_cat = nn.LayerNorm(d_cat)
        self.norm_cont = nn.LayerNorm(d_cont)
        self.dropout = nn.Dropout(dropout)

    def forward(self, z_cat, z_cont):
        """
        Applique la cross-attention.

        Args:
            z_cat (torch.Tensor): Latents catégoriels (batch_size, d_cat)
            z_cont (torch.Tensor): Latents continus (batch_size, d_cont)

        Returns:
            tuple[torch.Tensor, torch.Tensor]:
                - z_cat_enriched: Latents catégoriels enrichis (batch_size, d_cat)
                - z_cont_enriched: Latents continus enrichis (batch_size, d_cont)
        """
        batch_size = z_cat.size(0)

        z_cat_proj = self.proj_cat_to_model(z_cat)  # (B, d_model)
        z_cont_proj = self.proj_cont_to_model(z_cont)  # (B, d_model)

        # Ajouter une dimension de séquence pour MultiheadAttention
        # (B, d_model) -> (B, 1, d_model)
        z_cat_seq = z_cat_proj.unsqueeze(1)
        z_cont_seq = z_cont_proj.unsqueeze(1)

        # Cross-attention
        # Q = z_cat, K = V = z_cont
        z_cat_attn, _ = self.cross_attn_cat(
            query=z_cat_seq, key=z_cont_seq, value=z_cont_seq
        )
        z_cat_attn = z_cat_attn.squeeze(1)  # (B, d_model)

        # Cross-attention
        # Q = z_cont, K = V = z_cat
        z_cont_attn, _ = self.cross_attn_cont(
            query=z_cont_seq, key=z_cat_seq, value=z_cat_seq
        )
        z_cont_attn = z_cont_attn.squeeze(1)  # (B, d_model)

        z_cat_out = self.proj_model_to_cat(z_cat_attn)  # (B, d_cat)
        z_cont_out = self.proj_model_to_cont(z_cont_attn)  # (B, d_cont)
        z_cat_enriched = self.norm_cat(z_cat + self.dropout(z_cat_out))
        z_cont_enriched = self.norm_cont(z_cont + self.dropout(z_cont_out))

        return z_cat_enriched, z_cont_enriched
