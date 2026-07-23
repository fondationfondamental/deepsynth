"""scripts/joint_pipeline/cross_attention.py

Bidirectional cross-attention fusion module for joint latent representations.

Each VAE latent vector (cat/ord and continuous) is projected into a sequence
of small tokens. The two token sequences attend to each other via cross-attention,
allowing each modality to incorporate information from the other. A mean-pool
followed by a residual output projection then produces an enriched latent of
the same dimension as the input.

Architecture per modality:
    z (B, d)  →  in_proj  →  (B, n_tok, d_tok)  +  feat_emb
    cross-attention: cont tokens attend to cat tokens, and vice versa
    FFN post-attention (d_tok → hidden_dim → d_tok)
    mean-pool (B, n_tok, d_tok) → (B, d_tok)
    out_proj  →  delta (B, d)   [initialised to zero → identity at start]
    output = z + delta

Key design parameters:
    d_tok    : token dimension, kept small (16–32) to avoid overparameterising
               in_proj when d_latent is small (64–128).
    n_tok    : number of tokens per modality = min(n_features, max_tok).
    max_tok  : hard cap on token count (default 32).
    hidden_dim: FFN width, independent of d_tok.

Module structure:
    1. LatentFusion   – bidirectional cross-attention fusion module
    2. CrossAttentionFusion – alias for backward compatibility
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LatentFusion(nn.Module):
    """Bidirectional cross-attention fusion for cat/ord and continuous VAE latents.

    Projects each latent vector into a sequence of feature tokens, runs
    bidirectional cross-attention so each modality can attend to the other,
    then produces a residual correction in the original latent space.
    Output dimensions match input dimensions exactly.

    Args:
        d_cat (int)            : Dimension of the cat/ord latent vector.
        d_cont (int)           : Dimension of the continuous latent vector.
        hidden_dim (int)       : FFN width inside each cross-attention block.
        nhead (int)            : Number of attention heads (must divide d_tok).
        n_tok (int)            : Fallback token count if n_*_features not given.
        dropout (float)        : Dropout rate in attention and FFN layers.
        n_cat_features (int)   : Number of cat/ord features (sets n_tok_cat).
        n_cont_features (int)  : Number of continuous features (sets n_tok_cont).
        d_tok (int | None)     : Token dimension; defaults to max(16, hidden_dim//4).
        max_tok (int)          : Hard cap on n_tok_cat and n_tok_cont (default 32).
    """

    def __init__(
        self,
        d_cat,
        d_cont,
        hidden_dim=64,
        nhead=4,
        n_tok=8,
        dropout=0.1,
        n_cat_features=None,
        n_cont_features=None,
        d_tok=None,
        max_tok=32,
        **kwargs,
    ):
        super().__init__()
        self.d_cat  = d_cat
        self.d_cont = d_cont

        # Dimension des tokens : petite pour éviter la sur-paramétrisation
        # Règle : d_tok ≈ d_latent / n_tok pour que in_proj reste ~carré
        if d_tok is None:
            d_tok = max(16, hidden_dim // 4)
        # d_tok doit être divisible par nhead
        d_tok = max(nhead, (d_tok // nhead) * nhead)
        self.d_tok = d_tok

        # Nombre de tokens par modalité (plafonné à max_tok)
        self.n_tok_cont = min(n_cont_features if n_cont_features is not None else n_tok, max_tok)
        self.n_tok_cat  = min(n_cat_features  if n_cat_features  is not None else n_tok, max_tok)

        assert hidden_dim % nhead == 0, (
            f"hidden_dim ({hidden_dim}) doit être divisible par nhead ({nhead})"
        )
        assert d_tok % nhead == 0, (
            f"d_tok ({d_tok}) doit être divisible par nhead ({nhead})"
        )

        # z_latent → tokens  (expansion raisonnable : d_lat → n_tok * d_tok)
        self.in_proj_cont = nn.Linear(d_cont, self.n_tok_cont * d_tok)
        self.in_proj_cat  = nn.Linear(d_cat,  self.n_tok_cat  * d_tok)

        # Embeddings d'identité per-token : le token i sait qu'il représente la feature i
        self.feat_emb_cont = nn.Embedding(self.n_tok_cont, d_tok)
        self.feat_emb_cat  = nn.Embedding(self.n_tok_cat,  d_tok)

        # Cross-attention bidirectionnelle (d_tok pour Q/K/V)
        self.attn_cont = nn.MultiheadAttention(d_tok, nhead, dropout=dropout, batch_first=True)
        self.attn_cat  = nn.MultiheadAttention(d_tok, nhead, dropout=dropout, batch_first=True)

        self.norm_cont = nn.LayerNorm(d_tok)
        self.norm_cat  = nn.LayerNorm(d_tok)

        # FFN post-attention (d_tok → hidden_dim → d_tok)
        self.ff_cont = nn.Sequential(
            nn.LayerNorm(d_tok),
            nn.Linear(d_tok, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_tok),
        )
        self.ff_cat = nn.Sequential(
            nn.LayerNorm(d_tok),
            nn.Linear(d_tok, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_tok),
        )

        # Mean-pool tokens → delta dans l'espace latent d'origine
        self.out_proj_cont = nn.Linear(d_tok, d_cont)
        self.out_proj_cat  = nn.Linear(d_tok, d_cat)

        # Init zéro → delta=0 au départ, identité parfaite
        nn.init.zeros_(self.out_proj_cont.weight)
        nn.init.zeros_(self.out_proj_cont.bias)
        nn.init.zeros_(self.out_proj_cat.weight)
        nn.init.zeros_(self.out_proj_cat.bias)

    def forward(self, z_cat, z_cont):
        """Enrich both latent vectors via bidirectional cross-attention.

        Args:
            z_cat  (Tensor): Cat/ord latents of shape (B, d_cat).
            z_cont (Tensor): Continuous latents of shape (B, d_cont).

        Returns:
            tuple[Tensor, Tensor]:
                z_cat_enriched  (B, d_cat)  – z_cat  + residual delta from cont attention.
                z_cont_enriched (B, d_cont) – z_cont + residual delta from cat attention.
        """
        B = z_cat.shape[0]

        # Projection + feature identity embeddings
        tok_cont = (
            self.in_proj_cont(z_cont).view(B, self.n_tok_cont, self.d_tok)
            + self.feat_emb_cont.weight.unsqueeze(0)
        )
        tok_cat = (
            self.in_proj_cat(z_cat).view(B, self.n_tok_cat, self.d_tok)
            + self.feat_emb_cat.weight.unsqueeze(0)
        )

        # cont interroge cat : chaque token cont attend aux tokens cat
        attn_out, _ = self.attn_cont(
            self.norm_cont(tok_cont), tok_cat, tok_cat, need_weights=False
        )
        tok_cont = tok_cont + attn_out
        tok_cont = tok_cont + self.ff_cont(tok_cont)

        # cat interroge cont : chaque token cat attend aux tokens cont
        attn_out, _ = self.attn_cat(
            self.norm_cat(tok_cat), tok_cont, tok_cont, need_weights=False
        )
        tok_cat = tok_cat + attn_out
        tok_cat = tok_cat + self.ff_cat(tok_cat)

        # Mean-pool → delta résiduel
        delta_cont = self.out_proj_cont(tok_cont.mean(dim=1))
        delta_cat  = self.out_proj_cat(tok_cat.mean(dim=1))

        return z_cat + delta_cat, z_cont + delta_cont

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
        C_real=None,
    ):
        """Compute the fusion training loss.

        When VAE decoders are available, decodes the enriched latents to feature
        space and minimises MSE against the real cross-correlation matrix C_real,
        with a small reconstruction regulariser to prevent latent collapse.
        Falls back to latent-space MSE only when decoders are absent.

        Loss = MSE(C_batch, C_real)  +  0.05 * MSE(z_enriched, z_original)

        Args:
            z_cat (Tensor)      : Original cat/ord latents (B, d_cat).
            z_cont (Tensor)     : Original continuous latents (B, d_cont).
            z_cat_e (Tensor)    : Enriched cat/ord latents output by forward().
            z_cont_e (Tensor)   : Enriched continuous latents output by forward().
            cat_model           : Frozen cat/ord TabVAE (or None).
            cont_model          : Frozen continuous TabVAE (or None).
            cat_denorm (tuple)  : (mean, std) tensors to denormalise cat latents before decoding.
            cont_denorm (tuple) : (mean, std) tensors to denormalise cont latents before decoding.
            C_real (Tensor)     : Real cross-correlation matrix (n_cat_feat, n_cont_feat).

        Returns:
            Tensor: Scalar loss value.
        """
        B = z_cat.shape[0]

        loss_recon = F.mse_loss(z_cat_e, z_cat) + F.mse_loss(z_cont_e, z_cont)

        if cat_model is None or cont_model is None:
            return 0.05 * loss_recon

        z_cat_dec  = z_cat_e  * cat_denorm[1]  + cat_denorm[0]  if cat_denorm  else z_cat_e
        z_cont_dec = z_cont_e * cont_denorm[1] + cont_denorm[0] if cont_denorm else z_cont_e

        x_cont = cont_model.decode_from_latent(z_cont_dec)[0]

        cat_out    = cat_model.decode_from_latent(z_cat_dec)
        cat_logits = cat_out[2]
        ord_logits = cat_out[3]

        parts = []
        for l in cat_logits:
            if l.dim() < 2 or l.shape[1] == 0:
                continue
            idx = torch.arange(l.shape[1], dtype=l.dtype, device=l.device)
            parts.append((F.softmax(l, dim=1) * idx).sum(1, keepdim=True))
        for l in ord_logits:
            if l.dim() < 2 or l.shape[1] == 0:
                continue
            parts.append(torch.sigmoid(l).sum(1, keepdim=True))

        if not parts:
            return 0.05 * loss_recon

        x_cat = torch.cat(parts, dim=1)

        x_cat_n  = (x_cat  - x_cat.mean(0))  / (x_cat.std(0)  + 1e-8)
        x_cont_n = (x_cont - x_cont.mean(0)) / (x_cont.std(0) + 1e-8)
        C_batch = torch.mm(x_cat_n.T, x_cont_n) / B

        loss_corr = F.mse_loss(C_batch, C_real) if C_real is not None else -C_batch.abs().mean()

        return loss_corr + 0.05 * loss_recon


CrossAttentionFusion = LatentFusion
