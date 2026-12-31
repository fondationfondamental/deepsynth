# Continuous VAE: `deepsynth/vae_continue/`

A β-VAE that encodes the **continuous** variables of each patient (the `continue` columns, and the `_sin` / `_cos`
columns of the time variables) into a continuous latent space. Its decoder is a Gaussian mixture per variable
(a mixture density network). A controller adapts β during training. The categorical and ordinal variables have
their own VAE ([VAE_CAT.md](VAE_CAT.md)).

## Files

```
deepsynth/vae_continue/
├── model.py         TabVAE (encoder, mixture decoder), the loss, train_vae, latent encoding
├── search.py        the step search_continuous_vae: phased search of the settings, and the score
├── train.py         the step train_continuous_vae: final training, several runs (one seed each)
├── reconstruct.py   the step check_continuous_vae: decodes the latents of the chosen run back to a table
├── own_correlation.py  how well each column of each real patient is rebuilt from the patient's own latent
└── decode.py        decode_continuous_latents: decodes latents to a table (used by deepsynth/fusion/decode.py)
```

## Steps, in order

```
search_continuous_vae   ->  vae_continue/phased_search_results.csv, vae_continue/best_vae_config.json
train_continuous_vae    ->  vae_continue/trained_model/  (checkpoints, latents, loss histories, train_config.json),
                            vae_continue/run_metrics.csv
check_continuous_vae    ->  vae_continue/reconstructed_cont.csv
```

They run in the pipeline (`python run_pipeline.py --config my_run.config.yaml`), or alone on an existing
experiment folder:

```bash
python -m deepsynth.vae_continue.search      --config my_run.config.yaml --experiment experiments/<folder>
python -m deepsynth.vae_continue.train       --config my_run.config.yaml --experiment experiments/<folder>
python -m deepsynth.vae_continue.reconstruct --config my_run.config.yaml --experiment experiments/<folder>
```

Settings: `vae.search_phases`, `vae.continuous_search`, `vae.continuous_fallback`, `vae.continuous_training`,
`vae.continuous_score`. This VAE has no auxiliary conditioning heads.

## The model (`model.py`, `TabVAE`)

```
Encoder
  values (missing = 0) and presence masks (1 = observed), concatenated        (B, 2 * n_num)
      ->  Linear(-> hidden_dim) -> ReLU -> Linear(hidden_dim -> hidden_dim) -> ReLU
      ->  a transformer block on this single item: 2 layers, 1 head, feed-forward 4 * hidden_dim
      ->  fc_mu, fc_logvar  (hidden_dim -> z_dim)

Decoder
  z and the presence masks, concatenated                                       (B, z_dim + n_num)
      ->  Linear(-> hidden_dim) -> ReLU -> Linear(hidden_dim -> hidden_dim) -> ReLU
      ->  mixture heads, each Linear -> ReLU -> Linear, K components per variable (K = gmm_components):
            pi logits         (B, n_num, K)
            means mu_k        (B, n_num, K)
            log sigma_k       (B, n_num, K), clamped to [-5, 5]; with min_component_std > 0 the width
                              becomes exp(log sigma_k) + min_component_std
      ->  mask head (is the value observed?), by vae.continuous_training.missing_head_input:
            latent_and_pattern: ReLU -> Linear(hidden_dim -> n_num), on the decoder state (z and the masks)
            latent:             Linear(z_dim -> hidden_dim) -> ReLU -> Linear(hidden_dim -> n_num), on z only
```

### What the mask head reads: `vae.continuous_training.missing_head_input`

In training, the decoder always gets the real presence masks of the patient. Two consequences with
`latent_and_pattern` (every run before this setting):
- the mask head reads the decoder state, which holds the masks it must predict: it can copy them instead of learning
  which patients have missing values;
- when latents are decoded to new data, the decoder gets masks it never had in training: all 1 ("every value
  observed") in `decode.py` and `reconstruct.py`, nothing (read as all 0, "every value missing") in the fusion. Its
  values are shifted, and the mask head, given all 1, says "observed" almost everywhere; the calibration then picks
  the missing cells from small differences of these probabilities.

With `latent`, the mask head reads z only, so it cannot copy the masks. New data is decoded in the order of the
training (`model.py`, `decode_with_predicted_pattern`, used by `decode.py` and `reconstruct.py`):
1. the probability that each value is observed, from z;
2. in each column, the round(share x patients) most probable values are observed, the share being the real share of
   observed values of the column (`observed_cells`). A column without missing value gets none;
3. the decoder runs with z and these masks, the situation it was trained in;
4. one value is drawn per cell (as before); the cells not chosen stay missing.

The fusion decodes the latents of the real patients: with `latent` it gives the decoder their real masks (`fusion/train.py`).

The two heads have different layer names, so the saved weights tell which one a model has
(`deepsynth/utils/vae_rebuild.py`, `read_sizes`): a model saved before the setting is decoded exactly as before.
The setting changes the network: the continuous VAE must be trained again. `latent_and_pattern` keeps the results
of a config, byte for byte.

### The smallest width of a component: `vae.continuous_training.min_component_std`

Each value is given by a mixture of bell curves; `log sigma_k` sets their widths. In the loss, a narrower curve on
the right value always scores better, without limit (a known property of models with free widths: Mattei &
Frellsen 2018, arXiv:1802.04826). The model then gains more by copying a few columns almost exactly than by learning
the others, and which columns it neglects changes with the seed. With `min_component_std` above 0:

```
width = exp(log sigma_k) + min_component_std        (in normal scores; log sigma_k still clamped to [-5, 5])
```

Example with 0.2: a curve the network wants at width 0.01 gets 0.21, so copying one column very precisely no longer
outweighs the others. It is done in `decode_from_latent`, the one function that training, the checks, the search,
the fusion and the generation all call, so they all use the same widths. Too large a minimum blurs the values
(see the test on made-up data in `docs/EXTREMITIES_BRANCH_HISTORY.md`).

`0` (the value of every config written before the setting): nothing is added, the network and its saved weights are
those of before, byte for byte. Above 0 the minimum is saved with the weights (`saved_min_component_std`) and read
back when the model is rebuilt (`deepsynth/utils/vae_rebuild.py`), so a model is always decoded with the minimum it
was trained with. The setting changes the training: the continuous VAE must be trained again.

The model also has a layer `corr_mix` (n_num x n_num, initialised to the identity) applied to the mixture mean
`sum_k pi_k * mu_k`. The loss never uses that output, so `corr_mix` is not trained and stays the identity: it has
no effect.

## The loss (`model.py`, `vae_loss`)

```
L = rec_num + mean_anchor_weight * rec_num_mean + beta * KLD + mask_weight * mask_loss + corr_ssim_weight * ssim_loss
    + quantile_loss_weight * quantile_loss
```

- `rec_num`: negative log-likelihood of each observed value under its Gaussian mixture,
  `-log sum_k pi_k * N(x | mu_k, sigma_k)`, averaged as `vae.continuous_training.reconstruction_average` says
  (`observed_average`):
  - `cells` (every config written before the setting): one average over all observed cells of the batch. A column
    with 10 % of its cells observed weighs ten times less than a full column.
  - `columns`: each column is averaged over its own observed cells, then the columns are averaged; a column with no
    observed cell in the batch is left out. Every column weighs the same, whatever its share of missing values.

  Example, a batch with column A observed in 2 rows (errors 1 and 3) and column B in 6 rows (error 5 each): `cells`
  gives (1 + 3 + 6 x 5) / 8 = 4.25, `columns` gives (2 + 5) / 2 = 3.5. It applies to `rec_num` only, in training,
  in validation and in the score of the search; the other terms do not change.
- `rec_num_mean` ("mean anchor"): squared error between the mixture mean `sum_k pi_k * mu_k` and the observed value.
- `KLD`: `-1/2 * mean(1 + logvar - mu^2 - exp(logvar))`, the mean over the batch and the latent dimensions.
- `mask_loss`: BCE of the mask head against the presence masks.
- `ssim_loss` (`ssim_correlation_loss_cont`): compares the Pearson correlations of the batch (rows with every
  value observed; if fewer than `ssim_min_batch` rows are, all rows, each missing cell replaced by the mean of the
  observed values of its column in the batch) with those of a sample of the mixtures (Gumbel-softmax weights with temperature `gumbel_tau`,
  plus Gaussian noise). The variables are first reordered by a hierarchical clustering of the real correlations,
  so that correlated variables are neighbours. L1 term and 1 - SSIM, on the pairs whose real correlation is above
  `ssim_mask_threshold`; `ssim_alpha` weighs the two terms; batches smaller than `ssim_min_batch` skip it.
- `quantile_loss` (`quantile_matching_loss`): compares the distribution of the drawn values with the real one,
  per variable, on the observed values of the batch. Both are sorted and the k-th drawn value is compared with
  the k-th real value (a 1-D Wasserstein-2 between the two batch distributions); the outer `quantile_tail_share`
  of the ranks (half on each side, e.g. 0.1 = the outer 5 % on each side) weigh `quantile_tail_boost` times more:

  ```
  quantile_loss = mean over variables of  sum_k w_k (drawn_(k) - real_(k))^2 / sum_k w_k
  ```

  `rec_num` rewards each patient's own reconstruction, but nothing in it asks the spread of the drawn values to
  match the real spread: a decoder that pulls the extremes toward the middle is not penalised. This term is. Only
  the distributions count, not which drawn value belongs to which patient. Example: the three largest real values
  of a batch are 2.1, 2.3, 2.6 and the three largest drawn ones 1.6, 1.7, 1.8: the term is large there and its
  gradient pushes the drawn extremes outward. A batch of 128 has about 6 values in each 5 % tail, so the term is
  noisy from one batch to the next; it averages over the steps.

  `quantile_loss_weight: 0` turns it off: the training made before this setting, bit for bit (no random number is
  drawn for it). The SSIM and quantile terms share one draw of the mixtures. With the term on, each epoch line of the
  log gives its unweighted value (`quantile=`), to compare with `rec_num` when choosing the weight. It is part of
  the training and validation losses (early stopping), not of the ELBO that scores the search candidates.

`mean_anchor_weight`, `gumbel_tau`, `gmm_components`, `mask_weight`, `ssim_mask_threshold`, `ssim_alpha`,
`ssim_min_batch`, `quantile_loss_weight`, `quantile_tail_share`, `quantile_tail_boost`, `missing_head_input`,
`min_component_std` and `reconstruction_average` are in `vae.continuous_training`; `corr_ssim_weight` comes from the
search.

## The β controller (`model.py`, `train_vae`)

After each epoch, with `e = KLD - target_kld` (the mean KLD of the epoch):

```
I    = I + Ki * e          (not updated while beta is at beta_min with e < 0, or at beta_max with e > 0)
beta = clip(beta_min + Kp * e + I,  beta_min,  beta_max)
```

A KLD above its target raises β. During the last 10 epochs β is not updated any more. β starts at `beta_init`.
`target_kld`, `beta_max`, `Kp` and `Ki` are search settings; `beta_init` and `beta_min` are in
`vae.continuous_training`. Training stops early after `patience` epochs without a better validation loss.

**Which epoch is used.** The checkpoint `vae_run<k>_vae.pth` is saved at the best validation loss, but `train_vae`
does not reload it: the model it returns, which is scored and whose latents are saved, is the one of the last epoch
(see `SCIENCE_NOTES.md`, §14).

**A run is valid** (`beta_ok`) when its final β, rounded to 5 decimals, is strictly between
`vae.continuous_training.beta_valid_min` and `beta_max`. The same rule is used in the search and in the final
training.

## The search (`search.py`, step `search_continuous_vae`)

Four phases (`vae.search_phases`). Each phase tries every combination of its settings' candidate values
(`vae.continuous_search`: several values = searched, one value = fixed), keeps the best, and fixes it for the
next phases:

| Phase | Settings searched |
|---|---|
| phase1 | `z_dim`, `target_kld` |
| phase2 | `beta_max`, `Kp`, `Ki`, `corr_ssim_weight` |
| phase3 | `batch_size`, `epochs` |
| phase4 | `hidden_dim` |

If a phase is not in `vae.search_phases`, the settings of that phase **and of the phases before it** are taken
from `vae.continuous_fallback`.

Each candidate is trained `search_runs` times (seeds `first_seed`, `first_seed + 1`, ...). Runs that are not valid
(`beta_ok`) are left out; a candidate with no valid run is rejected. A candidate already trained in an earlier phase
is not trained again (its result is kept in memory during the step).

**The score** (lower is better), averaged over the valid runs. It is computed on a random share
`vae.continuous_training.val_ratio` of the patients, drawn after training, and their reconstruction by the VAE. The
weights are in `vae.continuous_score`:

```
score = marginal_distance_weight   * mean Wasserstein-1 distance between the real and the reconstructed variables
      + association_weight         * normalised Frobenius norm of the difference of their correlation matrices
      + val_loss_weight            * validation loss (the VAE loss with beta = elbo_beta, rec_num averaged as
                                     in training: reconstruction_average)
      + kld_gap_weight             * |KLD - target_kld| / target_kld
      + dead_dims_weight           * share of latent dimensions whose KL is below dead_dim_threshold
      + latent_variance_weight     * (1 - v / (v + 1)),   v = mean variance of mu per dimension
      + latent_independence_weight * (1 - independence),  independence = 1 - mean |Spearman| between dimensions
      + tail_weight                * tail mass error of the reconstructed variables   (only when tail_weight > 0)
```

**What "reconstructed" means** (`vae.continuous_score.decoded_values`):
- `mean`: the mixture mean of the decoder. It is pulled toward the middle by construction (an average of the
  components), and the pipeline never outputs it: the final decoding draws from the mixture.
- `draw`: one value drawn from the mixture, with the rule of the final decoding (a component from softmax(pi), then
  a value from its Gaussian). The draws use their own generator seeded with the run's seed, so they are reproducible
  and change no other random number. Use it when the score must see the tails, e.g. with the quantile loss.

**The tail term** (`tail_weight`, `tail_levels`): the tail mass error of `deepsynth/evaluation/tails.py` (the one of
the tail report and of the diffusion search) between the real and the reconstructed validation values, at the levels
`tail_levels`, over the columns with an observed value. With about 20 % of the patients scored, keep the levels at
0.05 or above on small data (a 1 % tail of 500 scored patients is 5 values). With `tail_weight: 0` the term is not
computed and the score is exactly the one above it.

Outputs: `vae_continue/phased_search_results.csv` (every candidate and its metrics; `tail_mass_error_mean` and
`_cv` when `tail_weight > 0`),
`vae_continue/best_vae_config.json` (the best settings).

## The final training (`train.py`, step `train_continuous_vae`)

Trains the VAE `final_runs` times with the best settings, seeds `first_seed`, `first_seed + 1`, ...
(`vae.continuous_training`). Each run is scored like in the search and checked with the same β rule.

Outputs, in `vae_continue/`:
- `trained_model/vae_run<k>_vae.pth`: the checkpoint of run k (best validation loss, see above);
- `trained_model/vae_run<k>_loss_history.pkl`: the training curves of run k;
- `trained_model/latents/latents_run<k>.npy`: the latents of every patient for run k, a sample
  `z = mu + eps * sigma` (not `mu`, unlike the categorical VAE);
- `trained_model/train_config.json`: the column lists, used to decode;
- `run_metrics.csv`: one row per run (score, metrics, `beta_ok`), with `own_correlation_lowest_mean` and
  `own_correlation_lowest_draw`: the lowest own correlation of the run's columns (see the reconstruction check). They
  are recorded only; they do not change which run is used. The log gives, for each run, these two values and their
  columns.

**Which run is used later:** every later step takes the run with the lowest score among the valid ones
(`deepsynth/utils/vae_runs.py`). Each run is a different network, so its latents are always decoded with its own
checkpoint.

## The reconstruction check (`reconstruct.py`, step `check_continuous_vae`)

Decodes the latents of the chosen run with its checkpoint and writes `vae_continue/reconstructed_cont.csv` (same
columns and type row as the processed dataset). For each patient and variable, one mixture component is drawn from
`pi`, then a value from its Gaussian. Missing values are calibrated: in each column, the values with the lowest
mask-head probabilities are set to missing, so that the share of missing values equals the share in the real data.
With `missing_head_input: latent`, the missing values are chosen first and the decoder runs with them (see above).
Seed: `decoding.seed`. The sizes of the network (`hidden_dim`, `z_dim`, number of mixture components) are read
from the shapes of the saved weights (`deepsynth/utils/vae_rebuild.py`), and loading is strict: a mismatch stops
the step.

Then it prints the **own correlation** of every column (`own_correlation.py`): the Spearman correlation between each
real patient's value and the value decoded from the same patient's latent, with the real missing cells,
- `mean`: from the mixture mean (does the latent know the value?);
- `draw`: from one value drawn from the mixture, as the generated table has (the mean plus the spread).

One line per column, the lowest first, then the lowest of each kind. Column names and correlations only. A column
the model neglects has a low `mean`: its decoded values do not follow the patients' real values, and no later step
can bring back its correlations with the other columns. If `mean` is high and `draw` low, the latent knows the value
and the width of the curves adds the noise (compare with `min_component_std`). The draws use their own generator and
the model is rebuilt without touching the global random state: the files of the run do not change.

## Design choices

- **Transformer block on a single item.** With one item, attention has nothing to compare, but the block still adds
  learned projections and a feed-forward layer on top of the first linear layers; it is kept for that capacity.
- **Gaussian-mixture decoder.** Clinical scores are often multimodal (e.g. one group around 0, another around 5);
  a single Gaussian would force one mode. A mixture of `gmm_components` Gaussians per variable can keep several.
- **Mean anchor with a small weight.** It keeps the mixture mean close to the real value, while staying weak enough
  not to pull all components to the same mean.
- **Latents saved as a sample `z`.** The latents given to the fusion and the diffusion are a draw around `mu`,
  slightly broader than `mu` itself.
