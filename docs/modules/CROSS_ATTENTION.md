# The fusion module: `LatentFusion` (`deepsynth/fusion/cross_attention.py`)

`LatentFusion` enriches each of the two latent spaces (categorical/ordinal VAE, continuous VAE) with information
from the other, before they are concatenated into the joint latent the diffusion model learns. It is a
bidirectional cross-attention between two sequences of tokens, with a residual output. The steps that train and
apply it are described in [JOINT_PIPELINE.md](JOINT_PIPELINE.md).

## Attention in one line

```
Attention(Q, K, V) = softmax(Q · K^T / sqrt(d)) · V
```

Each query token takes a weighted average of the value tokens, weighted by how well it matches each key token.
In a cross-attention, the queries come from one sequence and the keys and values from the other: here, the tokens
of one latent space attend to the tokens of the other.

## The architecture

Inputs: `z_cat` (B, d_cat) and `z_cont` (B, d_cont), the normalised latents of the two VAEs.

```
Tokens
  tok_cont = in_proj_cont(z_cont), reshaped to (B, n_tok_cont, token_dim) + feat_emb_cont (one embedding per token)
  tok_cat  = in_proj_cat(z_cat),   reshaped to (B, n_tok_cat,  token_dim) + feat_emb_cat

1. The continuous tokens attend to the categorical tokens
  tok_cont = tok_cont + MultiheadAttention(Q = LayerNorm(tok_cont), K = tok_cat, V = tok_cat)
  tok_cont = tok_cont + FFN_cont(tok_cont)

2. The categorical tokens attend to the continuous tokens updated in 1
  tok_cat  = tok_cat + MultiheadAttention(Q = LayerNorm(tok_cat), K = tok_cont, V = tok_cont)
  tok_cat  = tok_cat + FFN_cat(tok_cat)

3. Back to the latent spaces
  z_cont_enriched = z_cont + out_proj_cont(mean of tok_cont over its tokens)
  z_cat_enriched  = z_cat  + out_proj_cat(mean of tok_cat over its tokens)

FFN = LayerNorm -> Linear(token_dim -> hidden_dim) -> GELU -> Dropout -> Linear(hidden_dim -> token_dim)
```

- The two attentions run one after the other: the categorical tokens see the continuous tokens already enriched
  by step 1.
- Only the queries are normalised (`LayerNorm`); the keys and values are the tokens as they are. There is no
  normalisation of the outputs.
- `out_proj_cont` and `out_proj_cat` (Linear `token_dim -> d_cont`, `token_dim -> d_cat`) start at zero, so at the
  start of training the module is the identity: `z_enriched = z + 0`.
- The outputs have the same dimensions as the inputs.

## The tokens

- Each side has `n_tok = min(number of its columns, fusion.max_tokens)` tokens. The number of columns is the
  number of categorical + ordinal columns on one side, of continuous columns on the other.
- The tokens come from one linear projection of the **whole** latent (`in_proj`: `d -> n_tok * token_dim`), not
  from one variable each. Token *i* is identified only by its learned embedding `feat_emb[i]`. With more columns
  than `max_tokens`, there are simply `max_tokens` tokens.

## The loss (`LatentFusion.compute_loss`)

For each batch, with `C_real` the cross-correlation target computed once on the real data (rows: the
categorical and ordinal columns; columns: the continuous columns):

1. Undo the normalisation of the enriched latents, then decode them with the two frozen VAEs
   (`decode_cat_features`, `decode_cont_features`):
   - a categorical column gives its expected class index, `sum_k softmax(logits)_k * k`;
   - an ordinal column gives the number set by `vae.categorical_training.ordinal_expected_level` (the same as in the
     categorical VAE's correlation loss, see `VAE_CAT.md`): the sum of the sigmoids of its logits (`sigmoid_sum`,
     as before; it does not follow the level), or its expected level (`softmax`). `C_real` and the batches use the
     same one;
   - a continuous column gives its mixture mean (decoded with "all values missing" masks: `SCIENCE_NOTES.md`, §22;
     with `vae.continuous_training.missing_head_input: latent`, with the real masks of the batch's patients, see
     `VAE_CONT.md`).
2. Standardise each decoded column over the batch, and compute `C_batch = x_cat^T · x_cont / B`.
3. Loss:

```
loss = MSE(C_batch, C_real)
     + fusion.loss_recon_weight * ( MSE(z_cat_enriched, z_cat) + MSE(z_cont_enriched, z_cont) )
```

The second term keeps the enriched latents close to the originals. There is no other loss: if a VAE or `C_real` is
missing, or if the decoded columns do not match `C_real`, the training stops with an error.

## Settings

| Setting | Role |
|---|---|
| `fusion.token_dim` | width of a token (`d_tok`); must be a multiple of `fusion.nhead` |
| `fusion.max_tokens` | most tokens per side |
| `fusion.nhead` | attention heads of each `MultiheadAttention` |
| `fusion.hidden_dim` | width of the feed-forward layers; must be a multiple of `fusion.nhead` |
| `fusion.dropout` | dropout in the attention and the feed-forward layers |
| `fusion.loss_recon_weight` | weight of the second term of the loss |

The checkpoint `joint_latents/fusion_checkpoint.pth` stores the weights and every size of the module (`d_cat`,
`d_cont`, `hidden_dim`, `nhead`, `d_tok`, `dropout`, `n_tok_cat`, `n_tok_cont`). The step `encode_with_fusion`
rebuilds the module from it exactly, and stops if a size is missing.

## With and without the fusion

The pipeline builds both:
- `joint_latents_nocross/`: the two normalised latent spaces side by side, independent (the baseline);
- `joint_latents/`: the same after `LatentFusion`, each space enriched with the other. This is what the diffusion
  model learns.

Each is decoded back to a table and checked (`check_baseline`, `check_fusion`), so the effect of the fusion can be
compared.
