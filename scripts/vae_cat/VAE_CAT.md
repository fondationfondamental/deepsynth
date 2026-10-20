# Documentation — `scripts/vae_cat`

## Overview

This folder implements the cat/ord VAE stage of the DeepSynth pipeline.
It encodes **categorical and ordinal** patient features into a continuous latent
space using a β-VAE with adaptive KL control. Numeric (continuous) features are
handled separately in `scripts/vae_continue`.

The encoder backbone is a **ResidualMLP** (two residual FFN blocks with LayerNorm).
Auxiliary conditioning heads supervise the latent mean to geometrically encode
social/demographic variables (`COND_COLS`), making the latent space better
structured for downstream diffusion conditioning.

---

## File structure

```
scripts/vae_cat/
├── vae_tabular.py          # TabVAE model, loss functions, training loop
├── phased_search.py        # Phased hyperparameter search (4 phases)
├── run_training.py         # Multi-run training + best-run selection
└── decode_latents_VAE.py   # Decode latents → tabular CSV
```

---

## Execution order

```
phased_search        (find best hyperparameters)
    → run_training   (3 runs with different seeds → select best)
        → [encode_joint_latents uses the .npy latents produced here]
        → decode_latents_VAE  (optional standalone decoding)
```

---

## Script descriptions

### `vae_tabular.py`

Defines the full cat/ord VAE: model, loss, training loop, and latent encoding.

**Architecture:**

```
Encoder
  cat features  →  Embedding(c+1, emb_dim) + mask  →  concat
  ord features  →  Embedding(c+1, emb_dim) + mask  ─┘
  concat  →  ResidualMLP(in_dim → hidden_dim, 2 blocks)
         →  fc_mu(hidden_dim, z_dim)   = μ
         →  fc_logvar(hidden_dim, z_dim) = logvar

Decoder
  z  →  FC(z_dim → hidden_dim → hidden_dim)
     →  per-feature heads:
          cat[i]  : Linear(hidden_dim, cᵢ+1)  (cross-entropy)
          ord[i]  : Linear(hidden_dim, oᵢ+1)  (cumulative BCE)
          mask    : Linear(hidden_dim, 1) per feature (BCE)
```

**ResidualMLP block:** `LayerNorm → Linear(4×) → GELU → Dropout → Linear + residual`

**Auxiliary heads (`aux_heads`):** one linear head per `COND_COL` that predicts that
column's category from the latent mean `μ`. The cross-entropy loss with weight
`aux_weight` (config: `conditioning.aux_weight`) creates gradient pressure that structures the latent space around
these social variables.

**β PI controller:** `β` adapts each epoch to keep `KLD ≈ target_kld`:
```
error = target_kld - epoch_kld
β = clamp(β_prev + Kp·error + Ki·Σerror,  β_min,  β_max)
```

**Total loss:**
```
L = rec_cat + rec_ord + β·KLD + mask_weight·mask_loss + corr_ssim_weight·ssim_loss
```

**Outputs per training run:**
- `exp/vae_cat/vae_run<k>_vae.pth` — best-epoch checkpoint
- `exp/vae_cat/latents/latents_run<k>.npy` — latent matrix (N, z_dim)

---

### `phased_search.py`

Grid search over TabVAE hyperparameters, structured in four sequential phases.
Each phase fixes the best values from the previous phase and searches only its
own subset.

| Phase | Parameters searched | Current grid |
|-------|---------------------|--------------|
| **Phase 1** | `z_dim`, `target_kld` | z_dim=64, target_kld=3.0 |
| **Phase 2** | `beta_max`, `Kp`, `Ki` | 0.5 / 0.01 / 0.001 |
| **Phase 3** | `emb_dim`, `batch_size`, `epochs` | 3 / 256 / 60 |
| **Phase 4** | `hidden_dim` | 256 |

Each configuration is evaluated 3 times (different seeds) and scored by a
composite metric that balances reconstruction loss, KLD distance from target,
latent variance, latent independence, and dead dimensions.

**Outputs:**
- `phased_search_results.csv` — metrics for every tested configuration
- `best_vae_config.json` — best configuration, consumed by `run_training.py`

**Usage:**
```bash
PYTHONPATH=. python scripts/vae_cat/phased_search.py \
    --processed_csv data/AllSZ_processed_test3.csv \
    --phases phase1,phase2,phase3,phase4 \
    --results_csv exp/vae_cat/phased_search_results.csv \
    --best_config exp/vae_cat/best_vae_config.json
```

---

### `run_training.py`

Trains the TabVAE 3 times (seeds 42, 43, 44) using the best configuration from
`best_vae_config.json`, evaluates each run, and selects the best one.

**Training setup:**
- `continuous_cols = []` — numeric features are disabled; only `cat_cols` and `ord_cols` are used.
- `COND_COLS`: 15 social/demographic columns are supervised via auxiliary heads.
- `aux_weight` (config: `conditioning.aux_weight`): conditioning pressure on the latent mean.
- `corr_ssim_weight = 0.1`: mild SSIM correlation regularisation.

**β validity check:** a run is marked `beta_ok=False` if `β_final ≤ 0.001` or
`β_final ≥ beta_max`. Only `beta_ok=True` runs participate in best-run selection.

**Outputs:**
- `exp/vae_cat/run_metrics.csv` — per-run metrics + config
- `exp/vae_cat/train_config.json` — `{"cat_cols": [...], "ord_cols": [...]}` (used by decoders)
- `exp/vae_cat/latents/latents_run<k>.npy` — latent vectors

**Usage:**
```bash
PYTHONPATH=scripts/vae_cat python scripts/vae_cat/run_training.py
```

---

### `decode_latents_VAE.py`

Decodes a `.npy` latent file back to a tabular CSV using a trained TabVAE checkpoint.
Primarily used for standalone inspection; the diffusion pipeline calls
`decode_latents_diffusion_cat.py` instead (which has additional temperature/sampling options).

**Steps:**
1. Load column lists from `exp/vae_cat/train_config.json`.
2. Parse the processed CSV to recover cardinalities and the type-metadata row.
3. Infer `hidden_dim`, `emb_dim`, `z_dim` from the checkpoint (no need to pass them manually).
4. Run `TabVAE.decode_from_latent()` on the full latent matrix.
5. Post-process: argmax for cat/ord; stochastic mask → `-1` for missing values.
6. Reassemble and save CSV with the same column order and type-metadata row as the input.

> **Note:** `continuous_cols` is read with `.get("continuous_cols", [])` and defaults
> to an empty list because `train_config.json` no longer stores it for this VAE.

**Usage:**
```bash
PYTHONPATH=scripts/vae_cat python scripts/vae_cat/decode_latents_VAE.py \
    --checkpoint exp/vae_cat/vae_run2_vae.pth \
    --latents exp/vae_cat/latents/latents_run2.npy \
    --processed data/AllSZ_processed_test3.csv \
    --output exp/vae_cat/synth_vae_best_encoded.csv
```

---

## Key design choices

### ResidualMLP instead of TransformerBlock

The encoder uses a ResidualMLP (input projection + 2 residual FFN blocks) rather
than a Transformer. For a single-token sequence, multi-head self-attention adds no
inter-token interaction. The ResidualMLP gives equivalent capacity with lower
parameter count and faster training.

### Auxiliary conditioning heads

Rather than conditioning the decoder on demographic variables (which would require
them to be available at generation time), the model learns to encode them into the
latent space through supervised auxiliary heads on `μ`. This makes the diffusion
model's CFG conditioning more effective without changing the latent dimensionality.

### Ordinal cumulative BCE

Ordinal variables use a cumulative probability loss (BCE on all `P(y ≤ k)` thresholds)
rather than standard cross-entropy. This encodes the ordering constraint: predicting
class 2 when the true class is 3 is penalised less than predicting class 0.

### β PI controller

A proportional-integral controller adjusts `β` each epoch to keep `KLD ≈ target_kld`.
This prevents both posterior collapse (`β` too low) and over-regularisation (`β` too high)
without manual scheduling.

---

*Last updated: 2026-06-24*
