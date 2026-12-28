# Plan: make training and selection care about extreme values (three levels)

Status: plan, not started. Written 2026-12-21 for a coding agent working in this repository.
Owner: Engin. Background: `docs/TAIL_FIDELITY_PLAN.md`,
`docs/TAIL_METRICS.html`, `deepsynth/evaluation/tails.py`.

---

## 0. Rules (mandatory, read first)

1. **Never open, read, preview or print a data file** (CSV, NPY, PKL...) in `data/` or `experiments/`. Scores JSON
   and HTML reports are fine. Tests use fake data only.
2. `CLAUDE.md`: before writing code, explain what, why and how, with examples, and wait for Engin's approval.
   Do it **level by level** (one PR per level).
3. PEP8, type hints, docstrings, pytest (normal + edge + invalid cases).
4. Every new setting: in `run.config.example.yaml`, `tests/fixtures/pipeline.config.yaml`, every config file of the
   repository, validated in `deepsynth/config.py` (all keys required). **Every default
   switches the new behaviour off**, and `compare_experiments.py` on the reference must show no difference.

---

## 1. Why

Every loss and every selection score in the pipeline is an average over all patients and all variables (MSE,
negative log-likelihood, mean JSD, mean Wasserstein). The outer 5 % of a variable is about 5 % of those averages, so
nothing pushes the models to get it right. Measured on the reference run (see its tail report): the outer 5 % ratio is about 1.0
after the VAEs and clearly below 1 in the final synthetic data; guidance 1.0 did not change it; the post-sampling
corrections barely act (the two std rules never fired).

Three levels, from cheapest to deepest. Do them in this order; each one is evaluated before the next.

---

## 2. Before the three levels: two measurement additions (in `evaluate_tails`)

### 2.1 Tail recall (per patient)

The current tail mass ratio is distribution-level: it does not say whether the *same* patients stay extreme.
For the reconstruction stages only (continuous VAE, no fusion, with fusion), whose rows are the real patients in
the same order:
- for each continuous variable and side, the real patients beyond the real p95 (p5);
- **tail recall** = share of them whose reconstructed value is also beyond that threshold;
- **tail shrinkage** = median of (reconstructed − real) / real SD for those patients (negative on the upper side =
  pulled inward).
Report per stage: mean recall and median shrinkage over variables, both sides. Add a column to the stage table and
the per-variable table. Tests: identical tables → recall 1, shrinkage 0; reconstruction = 0.5 × real → recall < 1,
shrinkage < 0.

### 2.2 One tail number for selection

Add a function `tail_score(real, synthetic, levels) -> float` to `deepsynth/evaluation/tails.py` (the module already
has `tail_scores`, plural, which returns all stage scores: pick a name that cannot be confused with it, e.g.
`tail_mass_error`):
mean over continuous variables, both sides and the given levels of |log(ratio + 0.05)|, skipping undefined ratios.
0 = same tail mass as real; it grows when tails are too thin **or** too heavy (log makes 0.5 and 2.0 equally bad).
Example (made-up): ratios 0.75 and 0.70 → |log 0.80| and |log 0.75| ≈ 0.22 and 0.29. Tests on fake data.

---

## 3. Level 1: selection (choose models that keep the tails)

**What**: add the tail number to the diffusion search score.

- `deepsynth/diffusion/search.py`, `_score()` and `_fidelity_stats()`: compute `tail_score` on the decoded candidate
  vs the processed real data, at level 0.05 (inside the clip range, so it works with today's clip; add 0.01 once
  the clip is relaxed or removed).
- New keys: `diffusion.score_tail_weight` (default `0.0` = today) and `diffusion.score_tail_levels` (default
  `[0.05]`). Score = today's score + `score_tail_weight` × tail_score. Save `tail_score` per candidate in
  `diffusion_search_results.csv`.
- **More candidates**, otherwise selection has nothing to choose from (today 4). Add the denoiser width to the
  search: new searchable key `diffusion.search.hidden_layers`, e.g. `[[256, 256], [512, 512], [1024, 1024, 1024]]`
  (the current fixed `diffusion.hidden_layers` becomes its fallback). Explain to Engin how phases are organised
  before adding it.
- Same idea for the VAE run choice (optional, after the above): add the VAE-stage tail recall to the continuous VAE
  score with a weight defaulting to 0.

**Runs**: `configs/tail_guiding/<dataset>_select_tail.config.yaml` with `score_tail_weight: 1.0` and the widened
search. Compare with the reference (§6).

**Limit**: selection only picks among what training produces; if no candidate keeps the tails, this level cannot
fix it. And candidates are scored on the same patients they were trained on (no holdout).

---

## 4. Level 2: reweighting (show the model the extreme patients more often)

**What**: during diffusion training, draw patients who are extreme on some variable more often than the others.

- **Extremeness of a patient** (computed once, from `processed/dataset.csv`, aligned with the latent rows: row i of
  `latents_joint.npy` = row i of the processed table, sorted by patient id; assert the ids match):
  e_i = number of continuous variables where the patient is beyond that variable's p5 or p95
  (+ number of ordinal variables at their lowest or highest level, behind a flag).
- **Weight**: w_i = 1 + α × min(e_i, cap). Example with α = 1, cap = 3: a patient extreme on 2 variables is drawn 3×
  as often as a typical patient.
- **Where**: the batches come from `prepare_fast_dataloader` in `deepsynth/external/tab_ddpm_lib/data.py`
  (`FastTensorDataLoader`, uniform shuffle). Add a weighted variant: each batch draws row indices with probability
  ∝ w_i (with replacement), seeded. Do not change TabDDPM's loss code. The training split is made in
  `_prepare_latent_dataset_dir` (`deepsynth/diffusion/train.py`): carry the weights through the same permutation.
- New keys: `diffusion.tail_weighting.alpha` (default `0.0` = uniform = today), `.cap` (default 3),
  `.include_ordinal` (default false). Used by the search and the final run alike.

**Why it can distort, and the correction**: the model then learns a distribution where extreme patients are
over-represented (by exactly the weights). Two ways to handle it; implement A first:
- **A. Calibrate α**: run α ∈ {0.5, 1, 2} and keep the one whose outer-5 % ratios are closest to 1 (tail_score),
  with bulk scores unchanged.
- **B. Debias at generation** (optional): generate 1.5× the needed patients, compute each synthetic patient's
  extremeness with the **same** rule and thresholds, and keep it with probability w_min / w(x). In principle this
  restores the real proportions while the model has still seen extremes more often during training. Key
  `diffusion.tail_weighting.debias` (default false).

**Tests**: alpha 0 → identical batches to today (same seed); weights drawn in the right proportions over many
batches; misaligned ids → clear error; debias on a toy set restores the original share of extremes.

**Runs**: `configs/tail_guiding/<dataset>_weight_a05.config.yaml`, `_a1`, `_a2` (one change each).

**Risk**: extreme patients are the easiest to memorise. Watch the privacy section (distance to closest record,
close-to-real share) and, above all, get the patient holdout (SCIENCE_NOTES §1) before trusting any gain.

---

## 5. Level 3: a distributional loss term (penalise wrong tails directly)

Two places; start with the VAE (cheap), then the diffusion.

### 5.1 Continuous VAE decoder: quantile-matching loss

- For each batch: draw one value per patient and variable from the decoder's mixture with the **differentiable**
  sampling already used by the correlation loss (`ssim_correlation_loss_cont`: Gumbel-softmax weights,
  temperature `gumbel_tau`, plus Gaussian noise).
- Per variable, on observed values only: sort the drawn values and sort the real values of the batch; loss =
  Σ_k w_k (drawn_(k) − real_(k))², with larger weights w_k on the outer 10 % of ranks (e.g. 3× for the outer 10 %,
  1× elsewhere). This is a 1-D Wasserstein-2 between the two batch distributions, tilted toward the tails.
- Batch 128 gives ~6 values per 5 % tail: noisy. Allow a larger batch for this term or accumulate over 2–4 batches.
- New keys in `vae.continuous_training`: `quantile_loss_weight` (default `0.0`), `quantile_tail_share` (0.1),
  `quantile_tail_boost` (3.0).
- Tests: identical distributions → 0; drawn values shrunk toward the mean → positive, larger with the boost.

### 5.2 Diffusion: distribution term on the predicted clean latent

- Hook: `_run_step` in `deepsynth/diffusion/train.py` already adds an optional term on `pred_xstart` (the
  `correlation_weight` block). Add a second optional term there.
- Term: **sliced Wasserstein** between `pred_xstart` and the clean batch `x`: project both on m random unit
  directions (e.g. m = 64, redrawn each step, seeded), sort each projection, mean squared difference, with the same
  tail boost on the outer ranks.
- **Only on low-noise steps** (t below a share of the timesteps, e.g. the 30 % least noisy): at high noise the
  network's best answer is an average by design, and forcing its spread there would fight the main loss.
- New keys: `diffusion.tail_loss.weight` (default `0.0`), `.directions` (64), `.max_t_share` (0.3),
  `.tail_boost` (3.0).
- Tests: weight 0 → identical training to today (same seed); the term is 0 when `pred_xstart == x`; it ignores
  steps above `max_t_share`.

**Runs**: `configs/tail_guiding/<dataset>_qloss_vae.config.yaml` (quantile loss weight 0.1, 0.5) and
`<dataset>_swd_diffusion.config.yaml` (weight 0.05, 0.2). Weights are starting points; report the loss magnitudes of
each term in the log so they can be balanced.

**Option kept for later**: a tail loss in data space (decode `pred_xstart` through the frozen decoders inside the
diffusion training). Closest to what we measure, but much slower; only if 5.2 is not enough.

---

## 6. How to evaluate every run (same for all levels)

Compare with the user's reference run using the reports:
1. **Tails**: final outer-5 % ratios (vs the reference), tail_score, share of variables inside their chance range,
   tail recall at the VAE stage; 1 % ratios only once the clip is relaxed or removed.
2. **Bulk must hold**: JSD, Wasserstein, Frobenius, MMD, Fréchet, 2-/3-way accuracy gap to the real-vs-real ceiling,
   discriminator AUC.
3. **Privacy must not get worse**: distance to closest record (median and 5th percentile), close-to-real share,
   membership attack (with the caveat that there is no holdout yet).

Write results in `docs/results/TAIL_GUIDING_RESULTS.md`: one table (rows = runs, columns = the scores above) and the
decision per level.

---

## 7. Order

1. Measurement additions (tail recall, tail_score). One PR.
2. Level 1 (selection + wider denoiser search). One PR, then runs.
3. Level 2 (reweighting, calibrate α; debias optional). One PR, then runs.
4. Level 3, VAE part, then diffusion part. One PR each, then runs.

Stop and discuss with Engin after each step's results before starting the next one.
