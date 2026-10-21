# Documentation — `scripts/diffusion`

## Overview

This folder implements the conditional diffusion stage of the DeepSynth pipeline.
Its input is a joint latent space produced by the two VAE encoders (cat/ord + continuous).
Its output is a set of generated latent vectors that are decoded back into a synthetic tabular dataset.

The diffusion model is a **tab-DDPM** (tabular denoising diffusion probabilistic model) operating
entirely in the joint latent space. It is conditioned on social variables via
**classifier-free guidance (CFG)**, which allows generating data with controlled demographic profiles.

---

## File structure

```
scripts/diffusion/
├── prepare_conditions.py          # Extract conditioning variables from the processed CSV
├── phased_diffusion_search.py     # Hyperparameter search (phase 1 + phase 3)
├── run_diffusion.py               # Train + sample (main entry point)
├── train.py                       # Training loop
├── sample.py                      # Reverse diffusion sampling loop
├── decode_latents_diffusion_cat.py   # Decode cat/ord latents → tabular columns
├── decode_latents_diffusion_cont.py  # Decode continuous latents → tabular columns
├── diagnose_variance.py           # Diagnostic: track variance drift along the reverse chain
├── sample_from_prior.py           # Baseline: generate from N(0,I) prior (no diffusion)
└── select_best_vae_run.py         # Utility: pick best VAE checkpoint from a metrics CSV
```

---

## Execution order

```
prepare_conditions
    → phased_diffusion_search   (hyperparameter search)
    → run_diffusion             (final training + sampling)
        → decode_latents_diffusion_cat.py   (subprocess, via decode_joint_latents.py)
        → decode_latents_diffusion_cont.py  (subprocess, via decode_joint_latents.py)
```

---

## Script descriptions

### `prepare_conditions.py`

Extracts a set of social categorical variables from the preprocessed CSV and
encodes them as integer indices for use as conditioning signals during diffusion.

- Missing values (`-1`) are remapped to a dedicated missing token (last index).
- Output is row-aligned with `latents_joint.npy`: row `i` in `cond.npy` corresponds
  to row `i` in the latent array.

**Conditioning variables:** given with `--cond_cols` (no default). In the pipeline they come from `conditioning.columns` in the run config, which also feeds the cat VAE's auxiliary heads.

**Outputs:**
- `exp/diffusion/cond.npy` — `(N, n_cond)` int64 array
- `exp/diffusion/cond_cardinalities.json` — vocabulary size per conditioning variable

**Usage:**
```bash
PYTHONPATH=. python scripts/diffusion/prepare_conditions.py \
    --processed_csv data/AllSZ_processed_test3.csv \
    --out_npy exp/diffusion/cond.npy
```

---

### `phased_diffusion_search.py`

Grid search over diffusion hyperparameters, structured in two phases:

| Phase | What is searched | Grid in the original setting |
|-------|-----------------|------|
| **Phase 1** | `steps`, `num_timesteps` | steps=30000, timesteps=3000 (a single candidate) |
| **Phase 3** | `lr`, `scheduler` | lr ∈ {5e-5, 1e-4} × scheduler ∈ {linear, cosine} |

The candidate values come from the run config (`diffusion.search`, passed as `--search_grid`); the starting values
`diffusion.fallback` (`--search_fallback`) are used for the settings phase 1 does not search (`lr`, `scheduler`) and,
if phase 1 is skipped, as its result.

**Where the original values come from.** Their origin is not documented in this repository. For reference, the Optuna
search space of the TabDDPM tuning script (`tune_ddpm.py`, same folder) is: `steps` ∈ {5000, 20000, 30000},
`num_timesteps` ∈ {100, 1000}, `lr` from 1e-5 to 3e-3 (log scale), `batch_size` ∈ {256, 4096}. 30000 is the top of its
steps range; 3000 timesteps is not in that space. An earlier version of this grid was larger (steps {10000, 30000},
timesteps {1000, 3000}, lr also 2e-5) and was reduced in May 2026; the reason is not recorded.

Phase 2 is intentionally skipped (decoding parameters are set at decoding time, not here).

Each candidate is trained with **the same recipe as the final run**: all the training and sampling settings
(`gaussian_parametrization`, min-SNR, `p_uncond`, `cfg_scale`, denoiser layers, batch size, held-out shares, ...)
come from the `diffusion:` block of the run config, and the pipeline gives the same values to this search and to
`run_diffusion.py`. Only `steps`, `num_timesteps`, `lr` and `scheduler` are searched.

Each candidate is scored (lower is better) on the **decoded synthetic data**: its generated latents are decoded with the
VAEs, exactly as the final decoding does (settings from the `decoding:` block), and compared with the real data:

    score = mean_jsd + mean_wasserstein + frobenius_norm_normalized + score_latent_weight x latent_stats

where `latent_stats` = mean |mean| + mean |std - 1| of the generated latents (a guardrail), and `score_latent_weight`
is `diffusion.score_latent_weight` (0.2 in the original setting). If the decoding arguments (`--joint_config_path`
and the four VAE arguments) are not given, only the latent statistics are used. The result is written to
`best_phase.json`. Phase 3 starts from the best Phase 1 config.

**Outputs:** `exp/diffusion/search/` (includes `best_phase.json`, `best_phase1.json`, `best_phase3.json`)

**Usage:**
```bash
PYTHONPATH=. python scripts/diffusion/phased_diffusion_search.py \
    --latent_npy exp/joint_latents/latents_joint.npy \
    --parent_root exp/diffusion/search \
    --phases phase1,phase3 \
    --processed_csv data/AllSZ_processed_test3.csv \
    --cond_npy exp/diffusion/cond.npy \
    --cond_cardinalities_json exp/diffusion/cond_cardinalities.json
```

---

### `run_diffusion.py`

Main entry point. Calls `train.py` then `sample.py` in sequence.

**Key parameters (as used in the pipeline):**

| Parameter | Value | Role |
|-----------|-------|------|
| `--gaussian_parametrization` | `x0` | Predict the clean sample directly instead of the noise ε. Avoids the `1/√ᾱₜ` variance amplification at high noise levels. |
| `--use_min_snr --snr_gamma 5.0` | — | Min-SNR loss weighting: balances gradient contributions across timesteps so high-noise steps don't dominate. |
| `--cfg_scale 1.5` | — | Classifier-free guidance strength at sampling. `1.0` = no guidance, higher = stronger conditioning. |
| `--correlation_weight 0.0` | — | Correlation regularization during training (currently disabled). |
| `--num_samples` | config `diffusion.num_samples` | Number of synthetic patients to generate: a number, or `real` for as many as real patients. |
| `--best_diffusion_json` | `exp/diffusion/search/best_phase.json` | Gives `steps`, `lr`, `num_timesteps`, `scheduler` from the search results (the only settings read from it). |
| all other settings | config `diffusion:` block | `batch_size`, `weight_decay`, `seed`, `hidden_layers`, `dropout`, `p_uncond`, `val_fraction`, `test_fraction`, `sample_batch_size`, `clip_low`, `clip_high`, ... All required: none has a built-in default. |

`val_fraction` and `test_fraction` are the shares of the latents held out and **not used to train** the diffusion model
(10 % each in the original setting; set them to 0 to train on every patient).

If `--cond_npy` is provided, the model switches automatically to the `mlp_multicond`
backbone, which supports classifier-free guidance.

Use `--skip_train` to skip training and run only the sampling step (requires an existing
`model_ema.pt` in `parent_dir`):
```bash
PYTHONPATH=. python scripts/diffusion/run_diffusion.py \
    --latent_npy exp/joint_latents/latents_joint.npy \
    --best_diffusion_json exp/diffusion/search/best_phase.json \
    --parent_dir exp/diffusion/run \
    --num_samples 1000 \
    --use_min_snr --snr_gamma 5.0 \
    --cond_npy exp/diffusion/cond.npy \
    --cond_cardinalities_json exp/diffusion/cond_cardinalities.json \
    --cfg_scale 1.5 \
    --gaussian_parametrization x0 \
    --skip_train
```

**Output:** `exp/diffusion/run/` — includes `X_num_train.npy` (generated latent vectors)

---

### `train.py`

Training loop for the tab-DDPM model. Builds a `GaussianMultinomialDiffusion` object
from `tab_ddpm/` and trains it on the joint latents.

Supports two parametrizations:
- `eps` (default in tab-DDPM): the network predicts the added noise `ε`.
- `x0`: the network predicts the original clean sample directly.
  Preferred here because it avoids variance drift along the reverse chain.

---

### `sample.py`

Reverse diffusion loop: starting from `z_T ~ N(0,I)`, iteratively denoises toward `z_0`.

When CFG is active (`cfg_scale > 1.0`), each denoising step combines:
```
ε_guided = ε_uncond + cfg_scale × (ε_cond − ε_uncond)
```
This steers the generated samples toward the conditioning variables.

Latents are clipped at each step to `[clip_low, clip_high]` (default `[-4, 4]`) to
prevent runaway variance in `x0`-parametrization.

---

### `decode_latents_diffusion_cat.py`

Decodes the cat/ord portion of a generated joint latent vector back to tabular columns
using the trained cat/ord VAE decoder.

**Decoding modes** (controlled by CLI args passed from `decode_joint_latents.py`):

| Variable type | `sample=False` (default) | `sample=True` |
|--------------|--------------------------|----------------|
| Categorical | argmax over logits (most probable class) | multinomial draw from softmax |
| Ordinal | expected value: `E[class] = Σ prob_i × i`, rounded | multinomial draw from softmax |

Temperature `cat_temp` / `ord_temp` (default `1.0`, set to `1.5` in the pipeline):
- `> 1` flattens the softmax → more diverse outputs
- `= 1` standard softmax
- `< 1` sharpens toward the mode

Missing values: the VAE decoder has a dedicated missing-token logit. This token is
masked to `-1e9` before sampling so it cannot be selected as a real category.
Patients for whom the mask predictor outputs `0` are assigned `-1` (missing).

**Usage** (called as subprocess by `decode_joint_latents.py`):
```bash
PYTHONPATH=. python scripts/diffusion/decode_latents_diffusion_cat.py \
    --checkpoint exp/vae_cat/vae_run2_vae.pth \
    --latents exp/diffusion/run/temp_latents_cat.npy \
    --processed data/AllSZ_processed_test3.csv \
    --output exp/diffusion/run/temp_synth_cat.csv \
    --cat_temp 1.5 --ord_temp 1.5 --sample_cats --sample_ords
```

> **Note:** the cat/ord VAE no longer stores continuous columns in `train_config.json`
> (it only handles categorical and ordinal variables). `continuous_cols` is therefore
> read with `.get("continuous_cols", [])` and silently defaults to an empty list.

---

### `decode_latents_diffusion_cont.py`

Decodes the continuous portion of a generated joint latent vector back to tabular columns
using the trained continuous VAE decoder (MDN-VAE, Bishop 1994).

The continuous decoder is a **Mixture Density Network (MDN)**: for each feature it outputs
K mixing weights π_k, K means μ_k, and K log-scales log σ_k. Decoding proceeds as:
1. Draw one component `k ~ Categorical(softmax(π))` per patient per feature.
2. Sample `x ~ N(μ_k, σ_k)` from that component.

This preserves multimodal distributions in the synthetic data; collapsing to the weighted
mean `Σ_k π_k μ_k` would eliminate them.

Numerical missing-value masks are calibrated per column to match the empirical presence
rate from the real dataset (quantile-threshold method).

---

### `diagnose_variance.py`

Diagnostic script — not part of the main pipeline.

At each recorded timestep during the reverse chain, measures:
- `std(z_t)` — current state variance
- `std(eps_pred)` — model output variance
- `std(pred_x0_raw / clipped)` — x0 reconstruction before and after clipping
- `Cov(pred_x0, z_t)` — cross-correlation term in the variance budget
- `pct_clipped` — fraction of elements hitting the `±4.0` clip boundary

Useful to diagnose whether variance drift is coming from the model or from the clipping.

**Usage:**
```bash
PYTHONPATH=. python scripts/diffusion/diagnose_variance.py
```
(Paths are hardcoded at the top of the file — edit before running.)

---

### `sample_from_prior.py`

Baseline script — not part of the main pipeline.

Generates synthetic data by sampling latents directly from `N(0, I)` (the VAE prior),
then decoding with the same VAE decoders used by the diffusion pipeline.

Comparing this baseline against `synthetic_data_full.csv` shows how much the diffusion
model actually contributes: if the two are similar, the model is not learning useful structure.

**Usage:**
```bash
PYTHONPATH=. python scripts/diffusion/sample_from_prior.py \
    --joint_config_path exp/joint_latents/joint_config.json \
    --vae_cat_metrics exp/vae_cat/run_metrics.csv \
    --vae_cont_metrics exp/vae_continue/run_metrics.csv \
    --n_samples 5529 \
    --out_csv exp/prior_baseline/synthetic_data_prior.csv
```

---

### `select_best_vae_run.py`

Utility script. Reads a VAE metrics CSV (`run_metrics.csv`) and returns the
path to the checkpoint of the run with the lowest composite score.
Used internally by other scripts — not called directly by the pipeline.

---

## Key design choices

### x0-prediction vs ε-prediction

tab-DDPM originally predicts the noise `ε`. Here we use `x0`-prediction instead:
the network directly outputs an estimate of the clean latent `z_0` at each step.

The reason: in ε-prediction, the x0 reconstruction involves a `1/√ᾱₜ` factor that
amplifies any prediction error at high noise levels (`t` close to `T`), causing
variance to grow along the reverse chain. x0-prediction avoids this amplification.

### Classifier-free guidance (CFG)

During training, the conditioning vector is randomly dropped with probability `p_uncond=0.15`,
which forces the model to also learn the unconditional distribution.
At sampling time, two forward passes are run per step (one conditioned, one unconditioned)
and their outputs are combined with `cfg_scale`:

```
output_guided = output_uncond + cfg_scale × (output_cond − output_uncond)
```

`cfg_scale=1.0` → pure unconditional sampling.
`cfg_scale=1.5` → mild conditioning (as used in the pipeline).

### Temperature decoding

Temperature scaling is applied at the **decoder** level (not in the diffusion model itself).
`cat_temp=1.2` and `ord_temp=1.2` slightly flatten the softmax distribution, increasing
category diversity in the generated data without introducing implausible values.

---

*Last updated: 2026-06-24*
