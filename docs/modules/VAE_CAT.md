# Categorical/ordinal VAE: `deepsynth/vae_cat/`

A β-VAE that encodes the **categorical and ordinal** variables of each patient into a continuous latent space,
with a controller that adapts β during training. The continuous variables have their own VAE
([VAE_CONT.md](VAE_CONT.md)).

## Files

```
deepsynth/vae_cat/
├── model.py         TabVAE (encoder, decoder, auxiliary heads), the loss, train_vae, latent encoding
├── search.py        the step search_categorical_vae: phased search of the settings, and the score
├── train.py         the step train_categorical_vae: final training, several runs (one seed each)
├── reconstruct.py   the step check_categorical_vae: decodes the latents of the chosen run back to a table
└── decode.py        decode_categorical_latents: decodes latents to a table (used by deepsynth/fusion/decode.py)
```

## Steps, in order

```
search_categorical_vae   ->  vae_cat/phased_search_results.csv, vae_cat/best_vae_config.json
train_categorical_vae    ->  vae_cat/trained_model/  (checkpoints, latents, train_config.json), vae_cat/run_metrics.csv
check_categorical_vae    ->  vae_cat/reconstructed_cat.csv
```

They run in the pipeline (`python run_pipeline.py --config my_run.config.yaml`), or alone on an existing
experiment folder:

```bash
python -m deepsynth.vae_cat.search      --config my_run.config.yaml --experiment experiments/<folder>
python -m deepsynth.vae_cat.train       --config my_run.config.yaml --experiment experiments/<folder>
python -m deepsynth.vae_cat.reconstruct --config my_run.config.yaml --experiment experiments/<folder>
```

Settings: `vae.search_phases`, `vae.categorical_search`, `vae.categorical_fallback`, `vae.categorical_training`,
`vae.categorical_score`, and `conditioning.columns` / `conditioning.aux_weight` (final training only). The
reconstruction check also reads `decoding.seed` and `decoding.checks_draw` (with `decoding.sample_cats`,
`sample_ords`, `cat_temp`, `ord_temp` when `checks_draw` is true).

## The model (`model.py`, `TabVAE`)

```
Encoder
  each cat / ord variable  ->  Embedding(cardinality + 1, min(emb_dim, 50))   (+1: the "missing" token)
  embeddings + presence masks (1 = observed), concatenated
      ->  ResidualMLP: Linear(in -> hidden_dim), then 2 blocks of
          LayerNorm -> Linear(hidden_dim -> 4*hidden_dim) -> GELU -> Dropout(0.1) -> Linear(-> hidden_dim) + residual
      ->  fc_mu, fc_logvar  (hidden_dim -> z_dim)

Decoder
  z  ->  Linear(z_dim -> hidden_dim) -> ReLU -> Linear(hidden_dim -> hidden_dim) -> ReLU
     ->  per variable: a value head  Linear(hidden_dim -> cardinality + 1)
                       a mask head   Linear(hidden_dim -> 1)   (is the value observed?)

Auxiliary heads (final training only)
  one Linear(z_dim -> cardinality) per conditioning column typed `cat`, predicting that column from mu
```

## The loss (`model.py`, `vae_loss`)

```
L = rec_cat + rec_ord + beta * KLD + mask_weight * mask_loss + corr_ssim_weight * ssim_loss
    + aux_weight * aux_loss                       (final training only)
```

- `rec_cat`: cross-entropy per categorical variable, on observed values only, averaged over the variables.
- `rec_ord`: cumulative BCE per ordinal variable (one BCE per threshold `P(y <= k)`), observed values only.
- `KLD`: `-1/2 * mean(1 + logvar - mu^2 - exp(logvar))`, the mean over the batch and the latent dimensions.
- `mask_loss`: BCE of the mask heads against the presence masks.
- `ssim_loss` (`ssim_correlation_loss`): compares the Pearson correlations of the batch with those of its
  reconstruction (the expected values of the logits), with an L1 term and 1 - SSIM, on the pairs whose real
  correlation is above `ssim_mask_threshold`; `ssim_alpha` weighs the two terms, and batches smaller than
  `ssim_min_batch` skip it (all three in `vae.categorical_training`; `corr_ssim_weight` comes from the search).
  The value of an ordinal column there is set by `vae.categorical_training.ordinal_expected_level` (below).
- `aux_loss`: cross-entropy of the auxiliary heads.

### The number of an ordinal column: `vae.categorical_training.ordinal_expected_level`

The ordinal head gives, per patient, one raw score per level plus one for "missing". It is trained and sampled
through the softmax of these scores: one probability per level. Where the decoded columns are compared through
correlations (`ssim_loss` above, and the fusion: `CROSS_ATTENTION.md`), each ordinal column needs one number per
patient (`deepsynth/utils/ordinal_level.py`):
- `sigmoid_sum` (every config written before the setting): the sum of the sigmoids of all the scores. A sum does not
  depend on the order of the scores, so it does not say which level is high;
- `softmax`: the expected level, sum of level x probability over the real levels, the missing class left out and the
  others rescaled to 1.

Example, 4 levels, the model 99.6 % sure of one (raw score 7 on it, 0 elsewhere):

| Sure of level | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| `sigmoid_sum` | 3.00 | 3.00 | 3.00 | 3.00 |
| `softmax` | 0.01 | 1.00 | 2.00 | 2.99 |

With `sigmoid_sum`, a patient at level 0 and one at level 3 look the same to the correlations, so the correlations
of the ordinal columns cannot be learned there. The drawn values of the output do not use this number. The setting
changes no network: with `ssim_loss` off (`corr_ssim_weight: 0`) the VAE is unchanged, and the fusion must be trained
again. `sigmoid_sum` keeps the results of a config, byte for byte.

## The β controller (`model.py`, `update_beta`, called by `train_vae`)

After each epoch, with an error `e` computed from the mean KLD of the epoch:

```
I    = I + Ki * e          (not updated while beta is at beta_min with e < 0, or at beta_max with e > 0)
beta = clip(beta_min + Kp * e + I,  beta_min,  beta_max)
```

A positive `e` raises β. The sign of `e` is `vae.categorical_training.beta_error_sign`:

| Setting | Error | Effect |
|---|---|---|
| `kld_minus_target` | `e = KLD - target_kld` | KLD above its target raises β, which pulls the latents back toward the prior; below, β goes down. The controller settles where KLD = `target_kld`. The continuous VAE works this way. |
| `target_minus_kld` | `e = target_kld - KLD` | The opposite: KLD below its target raises β and pushes the KLD further down (and the other way round), so β runs to `beta_min` or `beta_max` instead of settling, and `target_kld` is not reached. The behaviour of every run made before this setting existed, and the value of the existing configs, so that they reproduce. |

```yaml
vae:
  categorical_training:
    beta_error_sign: kld_minus_target
```

With `target_minus_kld`, `target_kld` was never reached, so its value was never really tested: with
`kld_minus_target`, search it (e.g. `target_kld: [0.5, 1.0, 2.0]` in `vae.categorical_search`). The target is per
latent dimension (KLD is a mean over the dimensions). Unlike the continuous VAE, the categorical one keeps adjusting
β until its last epoch.

β starts at `beta_init`. `target_kld`, `beta_max`, `Kp` and `Ki` are search settings; `beta_init` and `beta_min`
are in `vae.categorical_training`. Training stops early after `patience` epochs without a better validation loss;
the checkpoint of the best validation loss is reloaded.

**A run is valid** (`beta_ok`) when its final β, rounded to 5 decimals, is strictly between
`vae.categorical_training.beta_valid_min` and `beta_max`. The same rule is used in the search and in the final
training.

## The search (`search.py`, step `search_categorical_vae`)

Four phases (`vae.search_phases`). Each phase tries every combination of its settings' candidate values
(`vae.categorical_search`: several values = searched, one value = fixed), keeps the best, and fixes it for the
next phases:

| Phase | Settings searched |
|---|---|
| phase1 | `z_dim`, `target_kld` |
| phase2 | `beta_max`, `Kp`, `Ki`, `corr_ssim_weight` |
| phase3 | `emb_dim`, `batch_size`, `epochs` |
| phase4 | `hidden_dim` |

If a phase is not in `vae.search_phases`, the settings of that phase **and of the phases before it** are taken
from `vae.categorical_fallback`.

Each candidate is trained `search_runs` times (seeds `first_seed`, `first_seed + 1`, ...), without the auxiliary
heads. Runs that are not valid (`beta_ok`) are left out; a candidate with no valid run is rejected. A candidate
already trained in an earlier phase is not trained again (its result is kept in memory during the step).

**The score** (lower is better), averaged over the valid runs. It is computed on a random share
`vae.categorical_training.val_ratio` of the patients, drawn after training, and their reconstruction by the VAE.
The weights are in `vae.categorical_score`:

```
score = marginal_distance_weight   * mean JSD between the real and the reconstructed variables
      + association_weight         * normalised Frobenius norm of the difference of their association matrices
      + val_loss_weight            * validation loss (the VAE loss with beta = elbo_beta)
      + kld_gap_weight             * |KLD - target_kld| / target_kld
      + dead_dims_weight           * share of latent dimensions whose KL is below dead_dim_threshold
      + latent_variance_weight     * (1 - v / (v + 1)),   v = mean variance of mu per dimension
      + latent_independence_weight * (1 - independence),  independence = 1 - mean |Spearman| between dimensions
```

Outputs: `vae_cat/phased_search_results.csv` (every candidate and its metrics), `vae_cat/best_vae_config.json`
(the best settings).

## The final training (`train.py`, step `train_categorical_vae`)

Trains the VAE `final_runs` times with the best settings, seeds `first_seed`, `first_seed + 1`, ...
(`vae.categorical_training`), this time with the auxiliary heads: one per column of `conditioning.columns` typed
`cat` (a conditioning column of another type gets no head, with a warning), weighted by `conditioning.aux_weight`.
Each run is scored like in the search and checked with the same β rule.

Outputs, in `vae_cat/`:
- `trained_model/vae_run<k>_vae.pth`: the checkpoint of run k;
- `trained_model/latents/latents_run<k>.npy`: the latents (mu) of every patient for run k;
- `trained_model/train_config.json`: the categorical and ordinal column lists, used to decode;
- `run_metrics.csv`: one row per run (score, metrics, `beta_ok`).

**Which run is used later:** every later step takes the run with the lowest score among the valid ones
(`deepsynth/utils/vae_runs.py`). Each run is a different network, so its latents are always decoded with its own
checkpoint.

## The reconstruction check (`reconstruct.py`, step `check_categorical_vae`)

Decodes the latents of the chosen run with its checkpoint and writes `vae_cat/reconstructed_cat.csv` (same columns
and type row as the processed dataset). How the values are picked depends on `decoding.checks_draw`:
- `false`: the most probable class of each value head, the "missing" class included; when "missing" is the most
  probable, the value is `-1`;
- `true`: as in the final table (`decode.py`), the "missing" class blocked. Categories are drawn from the softmax at
  `decoding.cat_temp` (`decoding.sample_cats: true`) or the most probable one is taken; ordinal levels are drawn at
  `decoding.ord_temp` (`decoding.sample_ords: true`) or are the expected level at `ord_temp`, rounded.

In both cases a value is then set to missing (`-1`) when a draw from its mask head says "not observed" (seed:
`decoding.seed`). The sizes of the network (`hidden_dim`,
`emb_dim`, `z_dim`) are read from the shapes of the saved weights (`deepsynth/utils/vae_rebuild.py`), and loading
is strict: a mismatch stops the step.

## Design choices

- **ResidualMLP encoder.** Each patient is a single item, so a transformer's self-attention would have no other
  token to attend to; a residual MLP is used instead.
- **Auxiliary heads instead of a conditioned decoder.** The conditioning columns are made readable from the latent
  (mu) by supervised heads, rather than given to the decoder, so the decoder does not need them at generation time.
  The aim is a latent space structured by these columns, for the conditioned diffusion.
- **Cumulative BCE for ordinals.** Predicting a level close to the true one costs less than a distant one.
- **β controller.** β is adapted each epoch from the gap between the KLD and its target, instead of a fixed schedule. Its sign is a setting (`beta_error_sign`, see above).
