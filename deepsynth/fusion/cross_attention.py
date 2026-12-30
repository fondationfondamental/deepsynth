"""deepsynth/fusion/cross_attention.py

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

Key design parameters (all given explicitly, from the run config via fusion/train.py):
    d_tok    : token dimension (config fusion.token_dim), kept small to avoid
               overparameterising in_proj when d_latent is small.
    n_tok_*  : number of tokens per modality = min(n_features, fusion.max_tokens),
               computed by fusion/train.py and saved in the checkpoint.
    hidden_dim: FFN width, independent of d_tok.

Module structure:
    1. decode_cat_features / decode_cont_features – the decoded feature values the fusion is
                        trained against (shared by fusion/train.py and LatentFusion.compute_loss)
    2. LatentFusion   – bidirectional cross-attention fusion module
    3. CrossAttentionFusion – alias for backward compatibility
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from deepsynth.utils.ordinal_level import ordinal_level


def decode_cat_features(cat_model, z, ordinal_expected_level="sigmoid_sum"):
    """Decode cat/ord latents into one soft number per categorical and ordinal column.

    The cat/ord VAE returns a tuple from decode_from_latent(); it is unpacked by name here,
    in the one place both fusion/train.py (C_real) and LatentFusion.compute_loss (the batch
    correlations) use, so they can never read different outputs:
        (numeric [empty], categorical logits, ordinal logits, numeric mask [empty], ...)

    Categorical columns give the expected class index (softmax x index); ordinal columns give
    ordinal_level (deepsynth/utils/ordinal_level.py) with vae.categorical_training.ordinal_expected_level:
    the sum of sigmoids as written by the original authors (sigmoid_sum), or the expected level (softmax).

    Args:
        cat_model: The frozen cat/ord VAE.
        z (Tensor): Its latents (B, z_dim).
        ordinal_expected_level (str): "sigmoid_sum" (as before the setting) or "softmax".

    Returns:
        Tensor (B, n_cat + n_ord): the categorical columns first, then the ordinal ones.

    Raises:
        ValueError: if the number of decoded columns is not n_cat + n_ord of the model (the
            correlation target would silently miss columns), or if there is no column at all.
    """
    _, cat_logits, ord_logits, *_ = cat_model.decode_from_latent(z)
    parts = []
    for l in cat_logits:
        idx = torch.arange(l.shape[1], dtype=l.dtype, device=l.device)
        parts.append((F.softmax(l, dim=1) * idx).sum(1, keepdim=True))
    for l in ord_logits:
        parts.append(ordinal_level(l, ordinal_expected_level))
    expected = cat_model.n_cat + cat_model.n_ord
    if expected == 0:
        raise ValueError("The cat/ord VAE has no categorical or ordinal column: nothing to fuse.")
    if len(parts) != expected:
        raise ValueError(
            f"The cat/ord VAE decoded {len(parts)} columns but has {expected} "
            f"({cat_model.n_cat} categorical + {cat_model.n_ord} ordinal)."
        )
    return torch.cat(parts, dim=1)


def decode_cont_features(cont_model, z, pattern=None):
    """Decode continuous latents into the weighted mean of each continuous column (num_mu).

    The decoder is given `pattern`, the real missing cells of the patients of z, if it is given. Without it, the
    decoder is given nothing (read as "every cell missing"), as before vae.continuous_training.missing_head_input
    existed; a model trained with missing_head_input: latent needs the pattern.

    Args:
        cont_model: Frozen continuous TabVAE.
        z (Tensor): Continuous latents (B, z_dim).
        pattern (Tensor | None): The real pattern of the same patients (B, n_num), 1 = observed.

    Returns:
        Tensor: num_mu (B, n_num).

    Raises:
        ValueError: if the number of decoded columns is not n_num of the model, if the pattern does not have one row
            per latent and one column per continuous column, or if a model with missing_head_input latent gets no
            pattern.
    """
    if pattern is not None and tuple(pattern.shape) != (z.shape[0], cont_model.n_num):
        raise ValueError(f"The pattern of missing cells is {tuple(pattern.shape)}, the latents need "
                         f"{(z.shape[0], cont_model.n_num)}: one row per patient of the latents.")
    if pattern is None and getattr(cont_model, "missing_head_input", "latent_and_pattern") == "latent":
        raise ValueError("A continuous VAE with missing_head_input: latent is decoded with the real pattern of the "
                         "patients: none was given.")
    num_mu = cont_model.decode_from_latent(z, pattern)[0]
    if num_mu.shape[1] != cont_model.n_num or cont_model.n_num == 0:
        raise ValueError(
            f"The continuous VAE decoded {num_mu.shape[1]} columns but has n_num = {cont_model.n_num}."
        )
    return num_mu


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
        nhead (int)            : Number of attention heads (must divide d_tok and hidden_dim).
        d_tok (int)            : Token dimension (config fusion.token_dim).
        dropout (float)        : Dropout rate in attention and FFN layers.
        n_tok_cat (int)        : Number of tokens of the cat/ord side.
        n_tok_cont (int)       : Number of tokens of the continuous side.

    Every argument is required: nothing is guessed, so a network rebuilt from a checkpoint
    (fusion/encode.py) has exactly the sizes it was trained with.
    """

    def __init__(
        self,
        d_cat,
        d_cont,
        *,
        hidden_dim,
        nhead,
        d_tok,
        dropout,
        n_tok_cat,
        n_tok_cont,
    ):
        super().__init__()
        self.d_cat  = d_cat
        self.d_cont = d_cont
        self.d_tok = d_tok
        self.n_tok_cat = n_tok_cat
        self.n_tok_cont = n_tok_cont

        assert hidden_dim % nhead == 0, (
            f"hidden_dim ({hidden_dim}) must be divisible by nhead ({nhead})"
        )
        assert d_tok % nhead == 0, (
            f"d_tok ({d_tok}) must be divisible by nhead ({nhead})"
        )

        # latent -> tokens (a moderate expansion: d_latent -> n_tok * d_tok)
        self.in_proj_cont = nn.Linear(d_cont, self.n_tok_cont * d_tok)
        self.in_proj_cat  = nn.Linear(d_cat,  self.n_tok_cat  * d_tok)

        # Identity embedding of each token: token i always gets the same learned vector
        self.feat_emb_cont = nn.Embedding(self.n_tok_cont, d_tok)
        self.feat_emb_cat  = nn.Embedding(self.n_tok_cat,  d_tok)

        # Bidirectional cross-attention (d_tok for Q/K/V)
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

        # Mean-pool tokens → delta in the original latent space
        self.out_proj_cont = nn.Linear(d_tok, d_cont)
        self.out_proj_cat  = nn.Linear(d_tok, d_cat)

        # Zero init: delta = 0 at the start, so the module starts as the exact identity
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

        # cont queries cat: each continuous token attends to the categorical tokens
        attn_out, _ = self.attn_cont(
            self.norm_cont(tok_cont), tok_cat, tok_cat, need_weights=False
        )
        tok_cont = tok_cont + attn_out
        tok_cont = tok_cont + self.ff_cont(tok_cont)

        # cat queries cont: each categorical token attends to the continuous tokens (already updated above)
        attn_out, _ = self.attn_cat(
            self.norm_cat(tok_cat), tok_cont, tok_cont, need_weights=False
        )
        tok_cat = tok_cat + attn_out
        tok_cat = tok_cat + self.ff_cat(tok_cat)

        # Mean-pool -> residual delta
        delta_cont = self.out_proj_cont(tok_cont.mean(dim=1))
        delta_cat  = self.out_proj_cat(tok_cat.mean(dim=1))

        return z_cat + delta_cat, z_cont + delta_cont

    def compute_loss(
        self,
        z_cat,
        z_cont,
        z_cat_e,
        z_cont_e,
        cat_model,
        cont_model,
        cat_denorm,
        cont_denorm,
        C_real,
        recon_weight,
        cont_pattern=None,
        ordinal_expected_level="sigmoid_sum",
    ):
        """Compute the fusion training loss.

        Decodes the enriched latents to feature space with the frozen VAE decoders and
        minimises MSE against the real cross-correlation matrix C_real, with a small
        reconstruction regulariser to prevent latent collapse. Every input is required:
        there is no fallback to a latent-space loss, because a fusion trained without the
        correlation target would be silently useless.

        Loss = MSE(C_batch, C_real)  +  recon_weight * MSE(z_enriched, z_original)

        Args:
            z_cat (Tensor)      : Original cat/ord latents (B, d_cat).
            z_cont (Tensor)     : Original continuous latents (B, d_cont).
            z_cat_e (Tensor)    : Enriched cat/ord latents output by forward().
            z_cont_e (Tensor)   : Enriched continuous latents output by forward().
            cat_model           : Frozen cat/ord TabVAE.
            cont_model          : Frozen continuous TabVAE.
            cat_denorm (tuple)  : (mean, std) tensors to denormalise cat latents before decoding.
            cont_denorm (tuple) : (mean, std) tensors to denormalise cont latents before decoding.
            C_real (Tensor)     : Real cross-correlation matrix (n_cat + n_ord, n_cont).
            recon_weight (float): Weight of the reconstruction regulariser (config fusion.loss_recon_weight).
            cont_pattern (Tensor | None): The real pattern of missing cells of the batch's patients, given to the
                continuous decoder (missing_head_input: latent); None as before.
            ordinal_expected_level (str): The number of an ordinal column (decode_cat_features); it must be the one
                C_real was computed with.

        Returns:
            Tensor: Scalar loss value.
        """
        B = z_cat.shape[0]

        loss_recon = F.mse_loss(z_cat_e, z_cat) + F.mse_loss(z_cont_e, z_cont)

        z_cat_dec = z_cat_e * cat_denorm[1] + cat_denorm[0]
        z_cont_dec = z_cont_e * cont_denorm[1] + cont_denorm[0]

        x_cont = decode_cont_features(cont_model, z_cont_dec, cont_pattern)
        x_cat = decode_cat_features(cat_model, z_cat_dec, ordinal_expected_level)

        x_cat_n  = (x_cat  - x_cat.mean(0))  / (x_cat.std(0)  + 1e-8)
        x_cont_n = (x_cont - x_cont.mean(0)) / (x_cont.std(0) + 1e-8)
        C_batch = torch.mm(x_cat_n.T, x_cont_n) / B
        if C_batch.shape != C_real.shape:
            raise ValueError(
                f"The batch correlation table is {tuple(C_batch.shape)} but C_real is {tuple(C_real.shape)}."
            )

        loss_corr = F.mse_loss(C_batch, C_real)

        return loss_corr + recon_weight * loss_recon


CrossAttentionFusion = LatentFusion
