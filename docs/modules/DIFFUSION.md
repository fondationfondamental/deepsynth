# Conditional diffusion: `deepsynth/diffusion/`

A TabDDPM-style denoising diffusion model that learns the distribution of the joint latents (one per patient,
from [JOINT_PIPELINE.md](JOINT_PIPELINE.md)), conditioned on the conditioning columns (e.g. sex and arm) with
classifier-free guidance. It generates new joint latents, which are then decoded by the two VAEs into the
synthetic table.

## Files

```
deepsynth/diffusion/
├── conditions.py   the step prepare_conditions: the conditioning columns, as integer codes
├── search.py       the step search_diffusion: search of the training settings, scored on decoded data
├── run.py          the step run_diffusion: final training with the best settings, then generation
├── train.py        the training loop (Trainer) and the dataset folder it trains on
├── tail_weighting.py  the sampling weights of diffusion.tail_weighting (extreme patients drawn more often)
├── sample.py       the generation (reverse diffusion) and the processing of the generated latents
├── utils.py        the denoiser network, the dataset, the moving average of the weights
└── tab_ddpm/       the diffusion core derived from TabDDPM (GaussianMultinomialDiffusion, the denoisers)
```

TabDDPM's helper library is in `deepsynth/external/tab_ddpm_lib/`. The generated latents are decoded by
`decode_synthetic` (`deepsynth/fusion/decode.py`, with `deepsynth/vae_cat/decode.py` and
`deepsynth/vae_continue/decode.py`).

## Steps, in order

```
prepare_conditions  ->  diffusion/cond.npy, diffusion/cond_cardinalities.json
search_diffusion    ->  diffusion/search/  (one folder per candidate, diffusion_search_results.csv,
                                            best_phase1.json, best_phase3.json, best_phase.json)
run_diffusion       ->  diffusion/run/     (the trained model, X_num_train.npy = the generated latents)
decode_synthetic    ->  diffusion/synthetic_data_full.csv, diffusion/synthetic_data_decoded.csv
                        (+ diffusion/derived_totals_synthetic.csv with decoding.derived_columns, see Decoding)
```

They run in the pipeline (`python run_pipeline.py --config my_run.config.yaml`), or alone on an existing
experiment folder:

```bash
python -m deepsynth.diffusion.conditions --config my_run.config.yaml --experiment experiments/<folder>
python -m deepsynth.diffusion.search     --config my_run.config.yaml --experiment experiments/<folder>
python -m deepsynth.diffusion.run        --config my_run.config.yaml --experiment experiments/<folder>
python -m deepsynth.fusion.decode decode_synthetic --config my_run.config.yaml --experiment experiments/<folder>
```

Settings: `conditioning.columns`, `diffusion.*` and `decoding.*`.

## The conditions (`conditions.py`, step `prepare_conditions`)

Reads the columns `conditioning.columns` from the processed dataset, as integer codes. A missing value (an empty
cell or any negative code) becomes a dedicated "missing" token: with `c` categories (codes `0 .. c-1`), the missing
token is `c`. `cond.npy` (N, number of columns) is row-aligned with the joint latents: row `i` is patient `i`.
`cond_cardinalities.json` gives the columns and their number of categories. In the pipeline the model is always
conditional (`conditioning.columns` is required and cannot be empty).

## The model and its training (`train.py`, `utils.py`, `tab_ddpm/`)

- **Data.** The joint latents are standardised again, per dimension (mean 0, std 1). A share `diffusion.val_fraction`
  and a share `diffusion.test_fraction` of the patients are held out and not used for training (the rest is the
  training split).
- **Denoiser.** A conditioned MLP (`mlp_multicond`) with the hidden layers `hidden_layers` (from the search) and
  dropout `diffusion.dropout`, taking the noisy latent, the timestep and the conditions.
- **Diffusion.** Gaussian diffusion over `num_timesteps` steps with the noise schedule `scheduler` (both from the
  search). With `diffusion.gaussian_parametrization: x0`, the network predicts the clean latent `z_0` directly
  (`eps`: it predicts the noise). The loss is `diffusion.gaussian_loss_type`; with `diffusion.use_min_snr`, each
  timestep's loss is weighted by min-SNR (`diffusion.snr_gamma`), so that the noisiest steps do not dominate.
  `diffusion.correlation_weight` (0 = off) adds, times this weight, two terms on the predicted clean latent `x0`,
  clamped to [-6, 6]: a variance penalty `mean((std(x0) - 1)^2) / 25` (std per dimension, over the batch) and the
  mean squared difference between the batch correlation matrix of `x0` and that of the real latents. Batches of
  fewer than 10 patients skip both.
- **Conditioning dropout.** During training each patient's conditions are replaced, with probability
  `diffusion.p_uncond`, by the "no condition" token, so the model also learns the unconditional distribution
  (needed for guidance).
- **Optimisation.** AdamW (`lr` from the search, `diffusion.weight_decay`), the learning rate falling linearly to 0
  over the `steps`; batches of `diffusion.batch_size`; gradient norm clipped to 1.0; seed `diffusion.seed`. The
  weights used for generation are a moving average of the training weights (rate 0.999).
- **Tail weighting** (`tail_weighting.py`, `diffusion.tail_weighting`). Off with `alpha: 0`: batches are uniform
  shuffles of the training split, the training made before this setting, bit for bit. With `alpha > 0`, each batch
  draws its patients with replacement, with a probability proportional to

  ```
  w_i = 1 + alpha x min(e_i, cap)
  e_i = number of continuous columns where patient i is beyond the real p(1 - level) or p(level)
        (+ ordinal columns at their lowest or highest observed level, with include_ordinal: true)
  ```

  Example (`alpha: 1`, `cap: 3`): a typical patient has weight 1; a patient extreme on 2 columns is drawn 3 times
  as often; on 5 columns, 4 times (the cap). The thresholds follow the tail metrics (`beyond_real_tail` in
  `deepsynth/evaluation/tails.py`); a missing value is never extreme; time columns are not counted. The draws use a
  generator of their own, seeded with `diffusion.seed`, so a run is reproducible and the other random numbers of the
  training do not change. The counts of patients per `e_i` and the share of extreme patients in a batch are printed
  (counts only). The weights apply to the search candidates and the final run alike.

  The model learns a distribution where extreme patients are over-represented by exactly these weights: too large
  an `alpha` makes the tails too heavy, which the tail mass error also penalises. `alpha` is set by comparing runs
  (e.g. 0.5, 1, 2) on the tail mass error and the other fidelity scores. Extreme patients are also the easiest to
  re-identify: check the privacy scores of a weighted run.

## Generation (`sample.py`)

1. `num_samples` latents are generated (`diffusion.num_samples`: a number, or `real` for as many as there are real
   patients), in batches of `diffusion.sample_batch_size`. Each one gets the conditions of a patient drawn from the
   training split.
2. Reverse diffusion from pure noise. At each step the predicted clean latent is clamped to a range fixed in the
   code: [-6, 6] with `x0`, [-4, 4] with `eps`.
3. **Classifier-free guidance.** With `diffusion.cfg_scale` above 1, each step runs the network twice, with the
   conditions and with the "no condition" token, and combines the two outputs:
   `output = output_uncond + cfg_scale * (output_cond - output_uncond)`. With `x0` the output is the predicted clean
   latent. With `cfg_scale = 1` only the conditioned pass runs (plain conditional sampling); the config does not
   accept values below 1. At generation the conditioning dropout is off.
4. The generated latents are clipped to `[diffusion.clip_low, diffusion.clip_high]`.
5. Each dimension is then rescaled to the mean and std of the training latents, and the standardisation of the
   training is undone. The result is `diffusion/run/X_num_train.npy`.

## The search (`search.py`, step `search_diffusion`)

Two phases (`diffusion.search_phases`), each trying every combination of its settings' candidate values
(`diffusion.search`: several values = searched, one value = fixed):

| Phase | Settings searched | The other settings |
|---|---|---|
| phase1 | `steps`, `num_timesteps`, `hidden_layers` | `lr`, `scheduler` from `diffusion.fallback` |
| phase3 | `lr`, `scheduler` | `steps`, `num_timesteps`, `hidden_layers` from the best of phase 1 (or `diffusion.fallback` if phase 1 is skipped) |

`hidden_layers` is the denoiser: each candidate is a list of layer widths, e.g.
`hidden_layers: [[256, 256], [512, 512], [1024, 1024, 1024]]` (three candidates). With one candidate the search is
the one made before the width was searched (same candidates, same folder names); with several, the width is in each
phase-1 folder name (`p1_s30000_t3000_h512x512`).

Every other setting is the one of the final run (the rest of the `diffusion:` block). Each candidate is trained,
generates latents, and is decoded by the two VAEs exactly as `decode_synthetic` does (settings of `decoding:`). It
is scored (lower is better):

```
score = mean JSD (categorical and ordinal columns) + mean Wasserstein (continuous columns)
      + normalised Frobenius norm of the correlation difference          (decoded data against the real data)
      + diffusion.score_latent_weight * ( mean |mean| + mean |std - 1| of the generated latents, per dimension )
      + diffusion.score_tail_weight  * tail mass error of the continuous columns  (decoded data against the real data)
```

The tail mass error (`deepsynth/evaluation/tails.py`, see `docs/TAIL_METRICS.html` §6b) is the mean of
`|log((ratio + 0.05) / 1.05)|` over the continuous columns, both sides and the levels `diffusion.score_tail_levels`
(e.g. `[0.05]`): 0 when every tail has the real mass, larger when tails are too thin or too heavy. It is computed on
normal scores, which keep the order of the values, so the tail masses are those of the original units (after the
preprocessing clip, if any: use levels inside the clip). It is saved for every candidate whatever its weight.
`score_tail_weight: 0` gives the score made before this setting, bit for bit. Two limits: the search only picks among
the candidates it trains, and it scores them on the patients they were trained on.

The fidelity terms are computed by the functions of `deepsynth/evaluation/fidelity.py`. A candidate already trained in
an earlier phase is not trained again. The best of each phase is written to `best_phase1.json` / `best_phase3.json`,
the best overall to `best_phase.json`, every candidate to `diffusion_search_results.csv`.

- Without `joint_config.json`, the candidates are not decoded and the score is the latent statistics alone,
  `mean |mean| + mean |std - 1|` (with `score_tail_weight` above 0 the search then stops with an error).
- The search resumes: in a candidate folder, training is skipped when `model_ema.pt` exists, generation when
  `X_num_train.npy` exists, and decoding when `synthetic_data_full.csv` exists.
- `phase2` in `diffusion.search_phases` is accepted and ignored (with a message).

On the origin of the candidate values in `run.config.example.yaml`: for reference, the search space of TabDDPM's
own tuning script (`tune_ddpm.py`, in the TabDDPM repository) is `steps` in {5000, 20000, 30000}, `num_timesteps` in
{100, 1000}, `lr` from 1e-5 to 3e-3. 30000 steps is the top of that range; 3000 timesteps is not in it.

## The final run (`run.py`, step `run_diffusion`)

Reads `steps`, `num_timesteps`, `lr`, `scheduler` and `hidden_layers` from `diffusion/search/best_phase.json` (the
only settings taken from the search; a result written before the width was searched has no `hidden_layers`, and
`diffusion.fallback.hidden_layers` is used, with a message), trains the model with the `diffusion:` settings, then generates the latents as above, in
`diffusion/run/`.

## Decoding the generated latents (step `decode_synthetic`)

See [JOINT_PIPELINE.md](JOINT_PIPELINE.md), Decoding. The generated latents are split, their normalisation is
undone, and each block is decoded by its VAE, with the settings of `decoding:`:

- categorical: `decoding.sample_cats` (draw from the softmax with temperature `decoding.cat_temp`, or take the most
  probable class); the "missing" output of the value head can never be drawn, a value is missing when the mask head
  says so;
- ordinal: `decoding.sample_ords` (draw with temperature `decoding.ord_temp`, or take the expected level, rounded;
  the expected level is also computed from the softmax at `ord_temp`);
- continuous: one mixture component drawn per patient and variable, then a value from its Gaussian. Each column
  keeps its real share of missing values. How the missing cells are chosen depends on the model's
  `vae.continuous_training.missing_head_input` ([VAE_CONT.md](VAE_CONT.md)): with `latent_and_pattern`, the decoder
  runs with "nothing missing", then the cells with the lowest mask-head probabilities are set to missing; with
  `latent`, the missing cells are chosen first from the latent (`observed_cells`), then the decoder runs with that
  pattern.

**Totals computed after generation (`decoding.derived_columns`, TEMPORARY).** With this setting, each total is
computed from its decoded items and added to `synthetic_data_decoded.csv`; the totals and their items are also
written to `diffusion/derived_totals_synthetic.csv`. The totals are not trained or generated by any model. The
setting is temporary.

Two more rules can act on the scale of the latents at decoding: a block whose std (over all its values) is above
`decoding.block_std_max_ratio` times the mean of its training stds per dimension is scaled down to that value
(`deepsynth/fusion/decode.py`), and the continuous decoder rescales latents whose std is above
`decoding.cont_std_max` to std 1 (`deepsynth/vae_continue/decode.py`). `null` turns either off; why it matters:
[JOINT_PIPELINE.md, Decoding](JOINT_PIPELINE.md#decoding-decodepy-decode_joint_latents).

## Design choices

- **x0 prediction.** With noise prediction, the estimate of the clean latent divides by `sqrt(alpha_bar_t)`, which
  amplifies errors at the noisiest steps; predicting the clean latent directly avoids that amplification.
- **Min-SNR weighting.** Balances the contribution of the timesteps to the loss.
- **Classifier-free guidance.** One model learns both the conditioned and the unconditioned distribution (thanks to
  the conditioning dropout); `cfg_scale` sets how strongly the generation follows the conditions.
- **Temperatures at decoding.** The diversity of the categories is set in the decoders (`decoding.cat_temp`,
  `decoding.ord_temp`), not in the diffusion model.

Open questions about this part: `SCIENCE_NOTES.md` (among others §23, the shared "missing" and "no condition"
token, and §24, the corrections of the generated latents).
