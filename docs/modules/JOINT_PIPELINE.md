# Documentation — `scripts/joint_pipeline`

## Overview

This folder implements the joint latent space stage of the DeepSynth pipeline.
It bridges the two VAE encoders (cat/ord and continuous) and the downstream diffusion model.

The core idea is to **enrich** each VAE latent space with cross-modal information before
concatenating them into a single joint representation for diffusion training and sampling.

---

## File structure

```
scripts/joint_pipeline/
├── cross_attention.py       # LatentFusion: bidirectional cross-attention module
├── train_fusion.py          # Train LatentFusion on the real cross-correlation target
├── encode_joint_latents.py  # Encode, fuse, and concatenate cat/ord + continuous latents
└── decode_joint_latents.py  # Split and decode joint latents back into tabular columns
```

---

## Execution order

```
vae_cat_train  +  vae_continue_train
    → copy_latents              (copy best latent arrays, no fusion)
    → train_fusion              (train LatentFusion cross-attention module)
    → encode_joint_latents      (apply fusion, normalise, concatenate → latents_joint.npy)
    → [diffusion stages]
    → decode_joint_latents      (split → decode each block as subprocess → merge CSV)
```

---

## Script descriptions

### `cross_attention.py`

Defines `LatentFusion`, the bidirectional cross-attention fusion module.

Each latent vector (cat/ord and continuous) is projected into a sequence of small feature
tokens. The two token sequences then **attend to each other** via cross-attention:
continuous tokens attend to cat tokens, and cat tokens attend to continuous tokens.
A mean-pool over tokens followed by a residual output projection then updates each
latent in-place.

```
z_cat  (B, d_cat)   →  in_proj  →  (B, n_tok_cat,  d_tok)  +  feat_emb
z_cont (B, d_cont)  →  in_proj  →  (B, n_tok_cont, d_tok)  +  feat_emb

cont tokens  attend to  cat tokens   →  delta_cont  →  z_cont + delta_cont
cat  tokens  attend to  cont tokens  →  delta_cat   →  z_cat  + delta_cat
```

**Key design choices:**

| Parameter | Value | Role |
|-----------|-------|------|
| `d_tok` | config `fusion.token_dim` (32 in the original setting, = hidden_dim//4) | Token dimension, kept small to avoid overparameterising `in_proj` |
| `max_tokens` | config `fusion.max_tokens` (32) | Hard cap on tokens per modality: with more features, several share a token |
| `n_tok_cat/cont` | min(n_features, max_tokens) | One token per feature, capped; saved in the checkpoint |
| `out_proj` init | zeros | Identity at the start of training; fusion is learned incrementally |

**Loss (during training):**
```
MSE(C_batch, C_real)  +  0.05 * MSE(z_enriched, z_original)
```
- `C_real`: true cross-correlation matrix between cat/ord and continuous features,
  computed once before training by decoding all real latents through the frozen VAEs. It has one
  row per categorical column and per ordinal column (`n_cat + n_ord`), and one column per
  continuous column. The decoding is done in one shared function (`decode_cat_features` in
  `cross_attention.py`) used for both `C_real` and the per-batch table, and the run stops if the
  number of decoded columns is not `n_cat + n_ord`. There is no fallback loss: if a decoder or
  `C_real` is missing, the run stops.
- The reconstruction regulariser (weight 0.05) prevents latent collapse.

---

### `train_fusion.py`

Trains the `LatentFusion` module.

**Training loop:**

1. Load and normalise the cat/ord and continuous latent arrays (same normalisation as
   `encode_joint_latents.py` so that encoded fusion weights are compatible).
2. Load both frozen VAE decoders from their best checkpoints (selected automatically).
3. Decode **all real latents** to feature space to compute `C_real` once.
4. Train `LatentFusion` with Adam + cosine annealing LR for 300 epochs:
   - gradient clipping at `fusion.grad_clip`
   - best checkpoint saved across all epochs
5. Save `fusion_checkpoint.pth` and `fusion_config.json`.

**Hyperparameters (as used in the pipeline):**

| Parameter | Value | Role |
|-----------|-------|------|
| `--nhead` | (required, config `fusion.nhead`) | Attention heads of the cross-attention |
| `--hidden_dim` | (required, config `fusion.hidden_dim`) | FFN width in LatentFusion |
| `--token_dim` | (required, config `fusion.token_dim`) | Width of one feature token |
| `--max_tokens` | (required, config `fusion.max_tokens`) | Cap on tokens per side |
| `--epochs` | (required, config `fusion.epochs`) | Training length |
| `--batch_size` | (required, config `fusion.batch_size`) | Mini-batch size |
| `--lr` | (required, config `fusion.lr`) | Initial LR |
| `--lr_final_ratio` | (required, config `fusion.lr_final_ratio`) | LR at the end of the cosine decay = lr x this |
| `--grad_clip` | (required, config `fusion.grad_clip`) | Gradient-norm clipping |
| `--loss_recon_weight` | (required, config `fusion.loss_recon_weight`) | Weight of the reconstruction regulariser |
| `--dropout` | (required, config `fusion.dropout`) | Dropout in attention and FFN |

The values used in the original setting are in `run.config.example.yaml`. None is built into the code,
and the encode step rebuilds the fusion from the sizes stored in its checkpoint (no fallback).

**Outputs:**
- `exp/joint_latents/fusion_checkpoint.pth` — trained weights + architecture metadata
- `exp/joint_latents/fusion_config.json` — architecture parameters for reconstruction

**Usage:**
```bash
PYTHONPATH=. python scripts/joint_pipeline/train_fusion.py \
    --cat_latents  exp/joint_latents/latents_cat.npy \
    --cont_latents exp/joint_latents/latents_cont.npy \
    --output_dir   exp/joint_latents \
    --nhead 4 --hidden_dim 128 --token_dim 32 --max_tokens 32 --dropout 0.1 \
    --epochs 300 --batch_size 256 --lr 3e-4 --lr_final_ratio 0.05 --grad_clip 1.0 --loss_recon_weight 0.05 \
    --vae_cat_metrics  exp/vae_cat/run_metrics.csv \
    --vae_cont_metrics exp/vae_continue/run_metrics.csv
```

---

### `encode_joint_latents.py`

Combines the best cat/ord and continuous latent arrays into a single joint representation.

**Steps:**
1. Select the best checkpoint for each VAE from its metrics CSV (`beta_ok=True`, lowest score).
2. Copy the matching `.npy` latent arrays into `out_dir`.
3. Normalise each latent array to mean=0, std=1 per dimension.
4. Optionally apply the trained `LatentFusion` module.
5. Concatenate along the feature dimension and save.

The normalisation statistics (`cat_mean`, `cat_std`, `cont_mean`, `cont_std`) are stored
in `joint_config.json` and used by `decode_joint_latents.py` to reverse the transform
before passing latents to the VAE decoders.

**Output files:**

| File | Shape | Description |
|------|-------|-------------|
| `latents_cat.npy` | (N, z_dim_cat) | Cat/ord VAE latents |
| `latents_cont.npy` | (N, z_dim_cont) | Continuous VAE latents |
| `latents_joint.npy` | (N, z_dim_cat + z_dim_cont) | Fused, normalised joint latents |
| `joint_config.json` | — | Dimensions, checkpoint paths, normalisation stats |

**CLI flags:**

| Flag | Default | Role |
|------|---------|------|
| `--use_cross_attention` | True | Apply LatentFusion before concatenation |
| `--no_cross_attention` | — | Skip fusion (simple concatenation) |
| `--no_normalize` | — | Keep raw VAE latents (skip per-dim normalisation) |
| `--fusion_checkpoint` | None | Path to trained fusion weights |

---

### `decode_joint_latents.py`

Reverses the encoding: splits joint diffusion latents back into cat/ord and continuous
blocks, decodes each with its own VAE, then merges the results into a single CSV.

**Steps:**
1. Load `joint_config.json` to recover `z_dim_cat` and `z_dim_cont`.
2. Select the best checkpoint for each VAE.
3. Split the joint latent matrix at the `z_dim_cat` boundary.
4. Denormalise each block using the statistics stored in `joint_config.json`.
   If the denormalised std exceeds 1.5× the training std, the latents are rescaled to
   prevent the VAE decoder from extrapolating too far outside its training range.
5. Save the split blocks to temporary `.npy` files.
6. Decode the cat/ord block via `decode_latents_diffusion_cat.py` (subprocess).
7. Decode the continuous block via `decode_latents_diffusion_cont.py` (subprocess).
8. Merge the two decoded DataFrames column-wise and save to `out_csv`.

> Subprocesses are used to isolate the two VAE codebases, which may have conflicting
> module-level state when imported together.

---

## Key design choices

### Why cross-attention with feature tokens?

A plain MLP fusion (concat → MLP → split) treats the entire latent vector as a single
opaque blob. By projecting each latent to **one token per feature**, the cross-attention
mechanism can learn which specific cat/ord features are correlated with which specific
continuous features — a more structured inductive bias.

### Why target C_real instead of maximising |C|?

Maximising the absolute cross-correlation (`-C.abs().mean()`) blindly creates correlations
whether or not they exist in the real data. Targeting `C_real` (the true Pearson matrix)
reinforces real correlations, suppresses spurious ones, and preserves marginal distributions.

### Why out_proj initialised to zeros?

The fusion module starts as an identity: `z_enriched = z + 0 = z`. Gradients then
accumulate from a stable starting point, avoiding the instability of a randomly
initialised residual correction. This is the same trick used in ResNets and LoRA.

### Why normalise latents before concatenation?

The two VAE latent spaces may have very different scales. Per-dimension normalisation
(mean=0, std=1) ensures that neither modality dominates the diffusion model's input and
that the normalisation can be perfectly inverted before decoding.

---

*Last updated: 2026-06-24*
