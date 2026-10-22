# Documentation — `scripts/vae_continue`

## Overview

This folder implements the continuous-variable VAE stage of the DeepSynth pipeline.
It encodes **numeric** patient features into a continuous latent space using a β-VAE
with adaptive KL control and a **Mixture Density Network (MDN)** decoder.
Categorical and ordinal features are handled separately in `scripts/vae_cat`.

The encoder is a **TransformerBlock** (two-layer, single-token self-attention) applied
after a small FC stack. The richer projection it provides compared to a plain MLP
allows the GMM decoder to produce multimodal distributions over numeric features —
collapsing it to a ResidualMLP causes GMM component collapse.

The GMM decoder outputs K=4 mixing weights π_k, K means μ_k, and K log-scales
log σ_k per feature. At sampling time, one component is drawn per patient per
feature and a value is sampled from the corresponding Gaussian (Bishop 1994).

---

## File structure

```
scripts/vae_continue/
├── vae_tabular.py          # TabVAE model, GMM loss, training loop
├── phased_search.py        # Phased hyperparameter search (4 phases)
├── run_training.py         # Multi-run training + best-run selection
└── decode_latents_VAE.py   # Decode latents → tabular CSV (standalone)
```

---

## Execution order

```
phased_search        (find best hyperparameters)
    → run_training   (3 runs with different seeds → select best)
        → [encode_joint_latents uses the .npy latents produced here]
        → decode_latents_VAE  (optional standalone decoding)
```

The diffusion pipeline calls `decode_latents_diffusion_cont.py` (in `scripts/diffusion`)
to decode generated latents — not this standalone script.

---

## Script descriptions

### `vae_tabular.py`

Defines the full continuous VAE: model, loss, training loop, and latent encoding.

**Architecture:**

```
Encoder
  numeric features  →  concat [value, mask] (B, n_num*2)
                     →  FC(n_num*2 → hidden_dim) + ReLU + FC + ReLU  = h
                     →  unsqueeze(1)  →  TransformerBlock(d=hidden_dim, heads=1, layers=2)   # one item per patient: the head count cannot matter
                     →  squeeze(1)
                     →  fc_mu(hidden_dim, z_dim)    = μ
                     →  fc_logvar(hidden_dim, z_dim) = logvar

Decoder
  z + mask_num  →  FC(z_dim+n_num → hidden_dim → hidden_dim)
  GMM heads (each with an internal ReLU hidden layer):
    dec_gmm_pi       → (B, n_num, K)   mixing weights logits
    dec_gmm_mu       → (B, n_num, K)   component means
    dec_gmm_logsigma → (B, n_num, K)   log component scales  [clamp −5, 5]
  Mask head:
    dec_mask_num     → (B, n_num)      presence logits
  Mixing layer:
    corr_mix         → (n_num, n_num)  linear mixing (init = eye), applied to weighted mean
```

**GMM NLL loss (Bishop 1994):**
```
rec_num = -log Σ_k π_k · N(x | μ_k, σ_k)   masked by presence
```

**Mean anchor loss (weight 0.05):**
```
rec_num_mean = MSE(Σ_k π_k · μ_k,  x_num)   masked by presence
```
Prevents GMM drift (all components converging to the same mean) without
forcing component collapse. Kept weak so multimodality is preserved.

**β PI controller:** `β` adapts each epoch to keep `KLD ≈ target_kld`.
The error is `e = epoch_kld − target_kld` (note sign convention: β increases
when KLD > target, pushing the posterior closer to the prior):
```
β = clamp(β_prev + Kp·e + Ki·Σe,  β_min,  β_max)
```
The last 10 epochs of training fix β to let the model converge stably.

**SSIM correlation loss (weight 0.4):**
Before computing SSIM, features are reordered by hierarchical clustering on the
real correlation matrix (`_cluster_order`), bringing strongly correlated pairs
adjacent so the local SSIM kernel captures them.

**Total loss:**
```
L = rec_num + 0.05·rec_num_mean + β·KLD + mask_weight·mask_loss
  + corr_ssim_weight·ssim_loss
```

**Outputs per training run:**
- `exp/vae_continue/vae_run<k>_vae.pth` — best-epoch checkpoint
- `exp/vae_continue/latents/latents_run<k>.npy` — latent matrix (N, z_dim)
  (sampled with reparameterization, not the deterministic mean)
- `exp/vae_continue/vae_run<k>_loss_history.pkl` — training curves

---

### `phased_search.py`

Grid search over TabVAE hyperparameters, structured in four sequential phases.

| Phase | Parameters searched |
|-------|---------------------|
| **Phase 1** | `z_dim`, `target_kld` |
| **Phase 2** | `beta_max`, `Kp`, `Ki`, `corr_ssim_weight` |
| **Phase 3** | `batch_size`, `epochs` |
| **Phase 4** | `hidden_dim` |

The candidate values of every parameter are given with `--search_grid` (a JSON object with
one list per parameter). In the pipeline they come from `vae.continuous_search` in the run
config: several values = searched, one value = fixed. In each phase every combination is
tried, the best one is kept and fixed for the next phase. If a phase is skipped (`--phases`),
it produces no best result, so the values of `--search_fallback` (one number per parameter) are
used instead. In the pipeline they come from `vae.continuous_fallback` in the run config; they
are not used when all four phases run. The values in `run.config.example.yaml` are the ones
that were typed into the original script.

Each configuration is trained `search_runs` times (different seeds) and scored by a composite
score (lower is better) that includes GMM reconstruction loss, KLD distance from target, latent
variance, latent independence, dead dimensions, the difference between the real and rebuilt
correlations, and **Wasserstein-1 distance** per numeric feature (mean over features). The weights
and thresholds of this score come from `vae.continuous_score` in the run config (passed as
`--score`). The score also decides which of the final runs is used by every later stage.

**Outputs:**
- `phased_search_results.csv` — metrics for every tested configuration
- `best_vae_config.json` — best configuration, consumed by `run_training.py`

**Usage:**
```bash
PYTHONPATH=. python scripts/vae_continue/phased_search.py \
    --processed_csv data/AllSZ_processed_test3.csv \
    --phases phase1,phase2,phase3,phase4 \
    --results_csv exp/vae_continue/phased_search_results.csv \
    --best_config exp/vae_continue/best_vae_config.json
```

---

### `run_training.py`

Trains the continuous TabVAE `final_runs` times (seeds `first_seed`, `first_seed + 1`, ...) using the
best configuration from `best_vae_config.json`, evaluates each run, and selects the best one.
The fixed training settings (learning rate, weight decay, gradient clip, validation share,
patience, `beta_init`, `beta_min`, mask weight, SSIM threshold, number of mixture components,
mean-anchor weight, Gumbel temperature, number of runs, first seed) come from
`vae.continuous_training` in the run config, passed as `--training` (JSON).

**Training setup:**
- `continuous_cols`: all columns tagged `continue` in the CSV metadata row, minus `usubjid`.
- `cat_cols = [], ord_cols = []`: no categorical or ordinal features.
- `corr_ssim_weight`: correlation SSIM regularisation, from the search result (`best_vae_config.json`).
- No auxiliary conditioning heads (the continuous VAE is unconditional).

**β validity check:** a run is marked `beta_ok=False` if `β_final ≤ beta_valid_min` or
`β_final ≥ beta_max` (the same rule in the search and in the final training). Only `beta_ok=True` runs participate in best-run selection.

**Outputs:**
- `exp/vae_continue/run_metrics.csv` — per-run metrics + config
- `exp/vae_continue/train_config.json` — `{"continuous_cols": [...], "cat_cols": [], "ord_cols": []}` (used by decoders)
- `exp/vae_continue/latents/latents_run<k>.npy` — latent vectors (reparameterized z)

**Usage:**
```bash
PYTHONPATH=scripts/vae_continue python scripts/vae_continue/run_training.py
```

---

### `decode_latents_VAE.py`

Decodes a `.npy` latent file back to a tabular CSV using a trained continuous
TabVAE checkpoint. Primarily used for standalone inspection; the diffusion pipeline
calls `decode_latents_diffusion_cont.py` instead (more options, MDN sampling).

**Steps:**
1. Load column lists from `exp/vae_continue/train_config.json`.
2. Parse the processed CSV to recover the type-metadata row.
3. Read `hidden_dim`, `z_dim` and the number of mixture components from the shapes of the saved weights (`scripts/utils/vae_rebuild.py`), not from the config: the config only lists candidates and the search picked one. Loading is strict: a mismatch stops the run.
4. Run `TabVAE.decode_from_latent()` to get GMM parameters.
5. Sample one GMM component per patient per feature via multinomial draw.
6. Apply calibrated missing-value masks: quantile threshold per column matched
   to the empirical presence rate from the real dataset.
7. Reassemble and save CSV with the same column order and type-metadata row.

**Usage:**
```bash
PYTHONPATH=scripts/vae_continue python scripts/vae_continue/decode_latents_VAE.py \
    --checkpoint exp/vae_continue/vae_run2_vae.pth \
    --latents exp/vae_continue/latents/latents_run2.npy \
    --processed data/AllSZ_processed_test3.csv \
    --output exp/vae_continue/synth_vae_best_encoded.csv
```

---

## Key design choices

### Why TransformerBlock and not ResidualMLP?

For a single token (sequence length = 1), the multi-head self-attention weight is
trivially 1.0 — but the V/O linear projections (`W_V`, `W_O`) are still real learned
transformations on top of the FFN. This additional learned linear path provides extra
encoder capacity compared to a plain residual MLP. In practice, removing the transformer
causes GMM component collapse (all components converge to the same mean), resulting in
effectively single-Gaussian decoding. The transformer is therefore kept for vae_continue.

### Why a GMM decoder?

Numeric features in psychiatric data often have multimodal distributions (e.g. a score
that clusters around 0 for one subgroup and around 5 for another). A single Gaussian
decoder would force the reconstruction to a single mode, losing this structure. The GMM
(K=4) preserves multimodality: different latent z values can activate different components
via the mixing weights π_k, producing diverse output distributions.

### Mean anchor loss (weight 0.05)

Without any constraint, the GMM components can drift so that their weighted mean
`Σ_k π_k·μ_k` diverges from the real value even though the NLL is low. The anchor loss
adds a small MSE pressure on the weighted mean. The weight is kept at 0.05 — too high
(e.g. 0.5) causes all components to converge toward the same mean, collapsing the GMM
to a single Gaussian.

### Reparameterized z (not deterministic μ)

Unlike vae_cat, `encode_dataset_and_save` here saves the reparameterized sample
`z = μ + ε·σ` rather than just `μ`. This keeps the downstream distribution slightly
broader, which benefits the diffusion model's training signal.

---

*Last updated: 2026-06-24*
