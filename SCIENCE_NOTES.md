# Scientific notes

Open questions about the method, not code bugs: each one changes how the results can be read or defended in the
article. Nothing here has been decided unless it says so. Some notes now have a setting that gives the alternative
(§4, §21, §22, §25, §27): the value of `run.config.example.yaml` keeps the behaviour of earlier runs, and the choice
is still open. For each note: the question, what the code does now, and what has to be decided.

Contents
- Study design: 1 holdout of patients, 2 the diffusion model's unused 20 %
- Fusion: 3 the correlation target, 4 how categories and ordinals become numbers, 5 tokens
- VAE search and training: 6 runs per candidate, 7 search without conditioning heads, 8 the converged-run rule,
  9 conditioning columns
- Diffusion: 10 steps and timesteps, 11 search recipe, 12 sampling temperatures
- Evaluation: 13 synthetic values off the real value grid
- Found during the refactoring (behaviour kept unchanged; 21 and 22 now have a setting): 14–24
- Found with the stage and latent checks: 25 the decoded tables use different decoding rules, **26 the continuous
  latents are random draws**
- Found with the tail checks: **27 the quantile transform sends some minimum and maximum values to ±5.2** (now an
  option: `preprocessing.normal_score`)

> **⚠ High impact: read §26 first.** The fusion and the diffusion learn the categorical latents as the encoder's
> means, but the continuous latents as one random draw per patient. The two halves of the joint latents are not the
> same kind of quantity, and nothing in the docs or the article says so. See
> [§26](#26--high-impact-the-continuous-latents-are-random-draws-not-the-encoders-means).

---

## Study design

### 1. There is no holdout of patients
**Question.** Should some patients be kept out of every training, so that privacy and accuracy can be tested the
standard way?

**Now.** Every model (both VAEs, the fusion, the diffusion model) trains on all patients of the input file.

**Why it matters, with an example.** Suppose the input has 2,000 patients, and a synthetic row is very close to real
patient number 17. Either the generator memorised patient 17 (a privacy problem), or patients like 17 are simply common.
With a holdout, say 400 patients never used in training, the two cases can be told apart: if synthetic rows are as close
to the 400 unseen patients as to the 1,600 training patients, nothing was copied; if they are much closer to the
training patients, something was. Without a holdout only a weaker comparison is possible.

**What the code does instead.** The report (`diffusion/report.html`, section "Global scores") compares the synthetic data
with two random halves of the real data, and the distance of a synthetic row to its closest real row with the distance
of a real row to its closest *other* real row. This shows whether synthetic rows are suspiciously close to real ones. It
is not a proof of privacy, because every real patient was seen in training. The pipeline step `evaluate_privacy` also
draws a random share of the real data after training (`privacy.holdout_frac`) and uses it as a held-out baseline; it is
not a holdout for the same reason: those patients were in every training.

**A holdout would give:** the standard privacy measures (distance to the closest training record against the distance to
the closest unseen record, the share of synthetic rows closer to training than to unseen patients, membership
inference), and a reference for the accuracy scores (what a same-size sample of unseen patients would score).

**Cost.** The models train on fewer patients (for example 80 %), which changes every result of the article. A possible
way: cut the holdout once in the first stage, from the config (a share of patients and a seed); every later stage trains
without it.

**Decide:** keep training on everyone and make no privacy claim, or cut a holdout.

### 2. The diffusion model sets aside 20 % of the latents and never uses them
**Now.** The diffusion model trains on 80 % of the latent vectors; 10 % validation and 10 % test are kept aside
(`diffusion.val_fraction`, `diffusion.test_fraction`) and never used for anything.

**Why it matters.** They are not unseen patients (the VAEs and the fusion saw them), so they are not a holdout (note 1),
and the model trains on less data than it could.

**Decide:** use them (for example as a real validation of the training), set both shares to 0 and train on everything,
or keep as is.

---

## Fusion

### 3. What the fusion is trained to preserve
**Now.** The fusion is trained so that the correlations between every categorical/ordinal column and every
continuous column, measured on the decoded data, match the real ones. The original code only covered the ordinal
columns, which looked like an oversight; the code now covers all the categorical and ordinal columns. This changes the
results compared with the original code.

**Decide:** are all the categorical and ordinal columns the intended target, or only the ordinal ones as before?

### 4. How categories and ordinals are turned into numbers for that correlation
**Now.** A categorical column becomes the expected class index (softmax probabilities times the class number
0, 1, 2, ...). An ordinal column becomes one number set by `vae.categorical_training.ordinal_expected_level`
(`deepsynth/utils/ordinal_level.py`; the same rule in the categorical VAE's correlation loss):
- `sigmoid_sum` (the value of `run.config.example.yaml`, the behaviour before the setting): the sum of its sigmoid
  outputs. A sum does not depend on the order of the scores, so it does not follow the level: a patient sure of the
  lowest level and one sure of the highest get the same number;
- `softmax`: the expected level (level x probability, summed over the real levels, the missing class left out).

**Why it matters.** For a nominal column such as a treatment arm (0, 1, 2) the class number has no order, so a
correlation with it is not meaningful unless the codes happen to be ordered.

**Status.** Partly addressed: `softmax` gives ordinal columns their expected level. The nominal question is still
open.

**Decide:** which ordinal rule to keep; and for nominal columns: keep, use only the ordinal columns for the
correlation, or encode them differently (for example one indicator per class).

### 5. Several features share one token
**Now.** The fusion uses at most `fusion.max_tokens` tokens per side (32 in `run.config.example.yaml`): with more
categorical/ordinal features than tokens, several features share one token.

**Decide:** is this sharing acceptable, or should each feature have its own token (more memory)?

---

## VAE search and training

### 6. One run per candidate in the search, three in the final training
**Now.** Each candidate of the VAE search is trained once (`search_runs: 1`); the final step trains three runs (three
seeds) and keeps the best.

**Why it matters.** With one run, the winner of the search can be the luckiest seed and not the best setting.

**Decide:** more runs per candidate (cost: time), or keep and say so.

### 7. The categorical search runs without the conditioning heads
**Now.** The auxiliary heads that guess the conditioning columns (weight `conditioning.aux_weight`) are used by the final categorical
VAE training only, not by its search. The search tunes a slightly different model from the one finally trained.

**Decide:** add the heads to the search, or keep and say so.

### 8. The rule that decides whether a VAE run "converged"
**Now.** A run counts only if its final beta is above `beta_valid_min` and below `beta_max` (both in the config). The
original code used a typed 0.49 instead of `beta_max` (0.5), so a run ending between 0.49 and 0.5 is accepted now and
was not before. The best run among the accepted ones is the one every later stage uses.

**Decide:** is the new bound the right one, and is the beta controller a valid way to select runs?

### 9. How the conditioning columns were chosen
**Now.** The diffusion model is conditioned on the columns of `conditioning.columns` in the user's config, and the
categorical VAE has auxiliary heads for the same columns. The reason for the choice of these columns in the reference
runs is not recorded in the repository.

**Decide:** who chose them and why; write it in the article.

---

## Diffusion

### 10. Why 30,000 steps and 3,000 timesteps
**Now.** The diffusion search tries 30,000 training steps and 3,000 noise timesteps (one value each in the config), and
learning rates 5e-5 and 1e-4 with a linear and a cosine schedule. An earlier, larger grid was reduced in May 2026 for a
reason that is not recorded. For comparison, the search space of the TabDDPM tuning script in the repository is
steps {5000, 20000, 30000}, timesteps {100, 1000}, learning rate 1e-5 to 3e-3; 3,000 timesteps is not in it.

**Decide:** a justification for these values (a reference, or a search that supports them).

### 11. The search now trains like the final run
**Now.** In the original code the diffusion search trained with a different recipe than the final run (`eps`
prediction, no min-SNR weighting, conditioning dropout 0.1, guidance 1.0, scored on latent statistics only). The search
now uses the final run's recipe (`x0` prediction, min-SNR on, dropout 0.15, guidance 1.5) and scores candidates on the
decoded synthetic data. Searches made with the old code cannot be compared with new ones.

**Decide:** confirm that this recipe is the one to defend; it is the one the final run always used.

### 12. Sampling temperatures of 1.5
**Now.** Categorical and ordinal values of the synthetic table are sampled with the temperatures `decoding.cat_temp`
and `decoding.ord_temp` (1.5 in `run.config.example.yaml`), which flatten the probabilities. The history of the
repository shows that these temperatures were once searched (a phase 2 over several values between 1.2 and 2.0); the
config sets both, and the diffusion search uses them as fixed values.

**Why it matters.** A temperature above 1 spreads the sampled categories more than the model's own probabilities, so
category shares can drift from the real ones (the report's Jensen-Shannon distances show it).

**Decide:** keep 1.5 with a justification, search it again, or use 1.0.

---

## Evaluation

### 13. Synthetic continuous values are not on the real value grid
**What was seen** (a reference run on real data, report section "Similarity"): a classifier separates real rows from
synthetic rows with an AUC of 1.000 (0.5 would mean it cannot).

**Why.** The real continuous columns take few distinct values, because they come from measures such as an age in years:
a few dozen distinct values on average per continuous column. The synthetic values come from a continuous model and
take many more (about a thousand on average), and for some columns none of the synthetic values is a value present in
the real data. A classifier only has to see that a value is "off the grid".

**What it means.** This is a property of the generated data, not of the score. The accuracy scores (binned
distributions) are not affected; the discriminator AUC and the MMD are.

**Decide:** snap synthetic continuous values to the real values (for example the nearest real value) before they are
judged or released, apply the discriminator to binned data, or report the AUC with this explanation.

---

## Found during the refactoring (behaviour kept unchanged)

### 14. The continuous VAE keeps the last-epoch model, not the best one
**What the code does.** `train_vae` of the continuous VAE (`deepsynth/vae_continue/model.py`) saves the weights of its
best validation epoch to `vae_run<k>_vae.pth`, but returns the model as it is when the loop stops (its docstring says
the best checkpoint is reloaded; the code never reloads it). The categorical VAE does reload its best checkpoint.

**Why it matters.** The training step evaluates and encodes with the returned model: the run's score and its saved
latents (`latents/latents_run<k>.npy`, used by the fusion and the diffusion) come from the last epoch, while every
later decoding loads the `.pth`, i.e. the best epoch. The latents and the decoder of a run do not come from the same
weights.

**Decide:** reload the best checkpoint at the end of `train_vae`, as the categorical VAE does (this changes the results
of every run), or keep it and state it.

### 15. The continuous decoder always samples the ordinal levels
**What the code does.** The command line of the original continuous decoder declared `--sample_ords` with
`action="store_true", default=True`, so it was always true: `decoding.sample_ords: false` in the config has no effect on
the continuous decoder (it still applies to the categorical/ordinal decoder). The refactoring keeps this behaviour,
explicitly (`deepsynth/vae_continue/decode.py`).

**Why it matters.** The continuous VAE has no ordinal columns in the current setting, so this is probably without
effect today; it would matter if ordinal columns were given to it.

**Decide:** make `decoding.sample_ords` apply to both decoders, or remove the option from the continuous decoder.

### 16. The β validity test uses β rounded to 5 decimals
**What the code does.** After each VAE training (search and final runs), the final β is rounded to 5 decimals
(`recorded_beta` in `deepsynth/utils/vae_runs.py`), the precision of the epoch lines in the log. That rounded value is
compared with the limits (`beta_valid_min < β < beta_max`, which gives `beta_ok`) and written to the metrics CSVs.
The refactoring keeps this rounding, so results stay identical.

**Why it matters.** Only for a β within 0.000005 of a limit: the rounded value can then fall on the other side of it,
and a run can be counted valid or not depending on the rounding. Rare, but it can change which run is selected.

**Decide:** keep the 5-decimal value, or compare the exact β (results may then differ slightly from earlier runs).

### 17. The categorical VAE training crashes if its validation loss is never finite
**What the code does.** `train_vae` in `deepsynth/vae_cat/model.py` sets `best_epoch` only when the validation loss
improves. If the training diverges from the first epoch (validation loss NaN, e.g. with a very large learning rate),
it never improves, and the training stops with `UnboundLocalError: best_epoch` instead of a clear message.

**Why it matters.** Only with settings that make the training diverge; the current configs do not.

**Decide:** report a diverging training with a clear error (or skip that configuration in the search).

### 18. The HTML report and the evaluation step give different MMD and Fréchet distances
**What the code does.** The evaluation step (`deepsynth/evaluation/fidelity.py`, printed in its log) and the HTML
report (`deepsynth/report/global_scores.py`) use the same MMD and Fréchet formulas, but the report loads and encodes
the data its own way. Three differences:
- the report does not turn the missing code `-1` of the categorical/ordinal columns into "missing" before the one-hot
  encoding, so the "missing" column appears twice and every missing value counts double. A large share of the
  categorical cells is missing in the reference data, so the effect is large: Fréchet 5.76 in the report, 4.77 in the
  evaluation step;
- it orders the one-hot columns differently (categorical and ordinal mixed), which changes the PCA under the Fréchet
  distance slightly (4.77228 instead of 4.77174 with the missing code fixed);
- it computes the RBF bandwidth of the MMD with its own copy of the formula (differs in the 16th digit).

`-1` really is missing: the raw reference file never contains the value -1 (checked), `build_dataset` writes -1 for an
empty raw cell, and the decoders write -1 where the VAE's missingness head decides a value is missing.

**Why it matters.** The paper and the report must show the same numbers, computed one way. The report's MMD, Fréchet
and distance scores (closest record, NNDR) are inflated by the doubled missing column.

**Done.** The report now calls the evaluation step's own `global_fidelity`, on data prepared the same way
(`evaluation_view` in `deepsynth/report/global_scores.py`: -1 becomes missing, same column order) and parsed the same
way (`pd.to_numeric`, in `read_report_inputs`). Its "all rows" MMD and Fréchet are exactly the evaluation step's
(reference run: 0.004160770707328343 and 4.771744417424295 in both). The half-sample columns, the discriminator AUC and the distance
scores use the same preparation and encoding, so they changed too; the accuracy scores did not.

**Still open: how the numbers are read from the CSV.** `pd.to_numeric`, used by the evaluation step and now by the report,
reads 2.7 % of the cells of the processed reference dataset 1–2 rounding steps off the value written in the file (at most
4.4e-16; e.g. `0.9300361275672913` is read as `0.9300361275672911`). `astype(np.float64)` reads them exactly. The effect
on the scores is negligible. **Decide:** keep `pd.to_numeric` (results identical to the earlier runs), or read exactly in
both places (the evaluation step's outputs then change in their last digits).

### 19. The exact-match rate cannot count a patient who has an empty cell
**What the code does.** `exact_match_rate` (`deepsynth/evaluation/privacy.py`) counts the synthetic patients whose values
are all equal to those of a real patient. An empty cell is never counted as equal to another empty cell, so a patient
with at least one empty cell is never counted, even when every filled value and every empty cell is the same. Example:
three real patients, two of them with an empty "sleep" answer; synthetic data = an exact copy of the three; the rate is
33 % instead of 100 %. Every real patient of the reference data has at least one empty cell, so the rate is 0 % for any
synthetic data of it.
The reported 0.00 % (Table 6) therefore does not show that no patient was copied.

**Why it matters.** It is the metric that should detect copied patients. Open question: should two patients with the
same filled values and the same empty cells count as a copy (empty cells are frequent, so the same missingness pattern
can also occur by chance)?

**Decide:** keep the metric as it is (as in the paper), or count empty cells as equal (the report's "identical rows"
already does), or report both.

### 20. The report has two distance-to-closest-record baselines
**What the code does.** The report shows two sets of distance scores:
- "Fidelity and privacy" (step `evaluate_privacy`): the real data is split into a reference set (80 %) and a held-out
  set (20 %, `privacy.holdout_frac`). DCR and NNDR of the synthetic records are measured against the reference set, and
  the baseline is the held-out real records against the same reference set;
- "Global scores", distances (`deepsynth/report/global_scores.py`): DCR and NNDR of the synthetic records against all
  real records, and the baseline is each real record against the nearest *other* real record.

They differ in their reference set, their baseline and their encoding: the privacy step fits its standardisation and
its categories on the real data only (`encode_pool`), the report's distances on the real and synthetic data together
(`_encode` in `deepsynth/report/global_scores.py`). So their values differ (reference run: DCR synthetic median 7.92
against the reference set, and a different value against all real records).

**Why it matters.** Two DCR numbers with different meanings in the same report can confuse a reader.

**Decide:** keep both (with their definitions in the report), or keep only the held-out baseline (the one in the paper).

### 21. The two VAEs' β controllers use opposite signs
**What the code does.** Both VAEs adapt β after each epoch from the gap between the epoch's KLD and its target
(`beta = clip(beta_min + Kp * e + I, beta_min, beta_max)`, with `I` accumulating `Ki * e`), but the error has
opposite signs:
- continuous VAE: `e = KLD - target_kld` (`train_vae` in `deepsynth/vae_continue/model.py`). KLD above the target
  raises β, which pulls the KLD back down: the KLD is driven toward its target;
- categorical/ordinal VAE: `e = target_kld - KLD` (`update_beta` in `deepsynth/vae_cat/model.py`, with the value
  `target_minus_kld` of `vae.categorical_training.beta_error_sign`). KLD below the target raises β, which pushes the
  KLD further down.

Both were unchanged by the refactoring (tag `v_leah`: `scripts/vae_cat/vae_tabular.py:1037`,
`scripts/vae_continue/vae_tabular.py:891`).

**What a reference run on real data shows** (final trainings):
- continuous VAE, `target_kld` 1.5: the KLD rises to about 1.9 and β rises from 0.010 to 0.038, pulling it back
  toward 1.5;
- categorical VAE, `target_kld` 4.0: the KLD stays between about 0.3 and 0.75, far below the target, while β
  rises steadily from 0.05 to about 0.16 (final β of the 3 runs: 0.157, 0.155, 0.170). With this sign, the
  controller does not bring the KLD toward its target.

**Why it matters.** The categorical VAE's β, its KLD and the validity rule (`beta_ok`, final β strictly between
`beta_valid_min` and `beta_max`) all depend on this controller, so it affects which settings the search picks and
which run is used.

**Status.** Partly addressed: the setting `vae.categorical_training.beta_error_sign` chooses the sign.
`target_minus_kld` (the value of `run.config.example.yaml`) keeps the behaviour above; `kld_minus_target` gives
`e = KLD - target_kld`, as in the continuous VAE, which brings the KLD toward its target.

**Decide:** whether the categorical sign is intended (and what the controller is meant to do there), or whether it
should be `kld_minus_target` as in the continuous VAE. Changing it changes every result.

### 22. The fusion decodes the continuous latents with "all values missing" masks
**What the code does** (with `vae.continuous_training.missing_head_input: latent_and_pattern`, the value of
`run.config.example.yaml` and the behaviour before the setting). The continuous VAE's decoder takes the presence masks
of the values as input, next to `z` (`_prepare_dec_input` in `deepsynth/vae_continue/model.py`). It receives
different masks depending on where it is called:
- during its own training: the real presence masks of the patients;
- when synthetic or reconstructed data is generated (`decode_latents` in `deepsynth/vae_continue/decode.py`,
  `_decode_with_calibrated_mask` in `deepsynth/vae_continue/reconstruct.py`): masks of 1 (every value observed);
- in the fusion (`decode_cont_features` in `deepsynth/fusion/cross_attention.py`, used for the target `C_real` and
  for each batch of the fusion loss): no mask is given, and the decoder then uses masks of 0, meaning every value
  missing (`_prepare_dec_input`).

So the continuous values from which the fusion's correlations are computed are decoded under a condition that the
VAE never saw in training and that is not the one used to generate data. `C_real` and the batch correlations use
the same condition, so they are consistent with each other. This is unchanged since before the refactoring
(tag `v_leah`, `scripts/vae_continue/vae_tabular.py:327`).

**Why it matters.** The fusion is trained to reproduce the cross-correlations of values decoded this way. If they
differ from the values decoded at generation, the fusion is tuned on other values than the ones it affects.

**Status.** Fixed as an option: with `missing_head_input: latent`, the head that predicts the missing cells reads the
latent only, so the decoder can be given a pattern everywhere. The fusion gives it each patient's real pattern (for
`C_real` and for every batch of the loss), and the generation and the checks choose the missing cells first, from the
latent (each column keeps its real share), then decode the values with that pattern (`decode_with_predicted_pattern`
in `deepsynth/vae_continue/model.py`). With the default `latent_and_pattern`, everything above is unchanged.

**Decide:** keep `latent_and_pattern`, or switch to `latent`. That changes the continuous VAE, the fusion training and
every later result.

### 23. A missing conditioning value is treated as "no condition"
**What the code does.** In `prepare_conditions` (`extract_conditions` in `deepsynth/diffusion/conditions.py`), a
missing conditioning value (empty cell or negative code) gets the token `c`, where `c` is the number of categories of
that column. Each column has one embedding per token, and index `c` is also that column's "no condition" token
(`cond_embs` of `MLPDiffusionMultiCond` in `deepsynth/diffusion/tab_ddpm/modules.py`): the conditioning dropout in
training (`diffusion.p_uncond`, all the columns of a patient at once, in its `forward`) and the unconditional pass of
classifier-free guidance (`sample_with_cond` in `deepsynth/diffusion/tab_ddpm/gaussian_multinomial_diffsuion.py`) use
it. For example, with the conditioning columns sex and arm, a patient whose sex is missing is, for the model,
conditioned on its arm only, with "no condition" for sex. At generation the conditions are drawn
from the training patients, so some generated rows carry this token for a column: they are generated without
condition on that column.

**Why it matters.** "Unknown sex" and "no condition on sex" share one embedding: the model cannot tell a patient
whose sex is unknown from one whose sex was hidden for the guidance, and the unconditional side of the guidance is
learned partly from patients with a missing value.

**Decide:** keep it, or give "missing" its own token, separate from "no condition" (that changes the conditions,
the training and every later result).

### 24. The generated latents are corrected several times after sampling
**What the code does.** After the reverse diffusion, the generated latents go through:
1. a clip to `[diffusion.clip_low, diffusion.clip_high]` (`sample` in `deepsynth/diffusion/sample.py`);
2. a rescaling of every dimension to the mean and std of the training latents ("moment matching",
   `_multicond_postprocess` in `deepsynth/diffusion/sample.py`), applied after the clip, so values can leave the clip
   range again;
3. at decoding, the rule `decoding.block_std_max_ratio` on the std of each block (`shrink_block` in
   `deepsynth/fusion/decode.py`; 1.5 in `run.config.example.yaml`, `null` = off);
4. in the continuous decoder, the rule `decoding.cont_std_max`: a rescaling to std 1 when the std is above that number
   (`shrink_latents` in `deepsynth/vae_continue/decode.py`; 1.2 in `run.config.example.yaml`, `null` = off).

Rules 3 and 4 are config settings and can be turned off; rules 1 and 2 cannot.

Inside the chain, the predicted clean latent is also clamped to a range fixed in the code ([-6, 6] with `x0`),
independent of the config.

**What it does to the search score.** The score adds `diffusion.score_latent_weight * (mean |mean| + mean |std - 1|)`
of the generated latents. After step 2 these statistics are fixed by the training latents, not by the candidate. In
a reference search on real data, all 5 candidates have exactly the same values (`latent_mean_abs` 0.008911,
`latent_std_abs_err` 0.006686, i.e. 0.00312 of each score): this term never changes the ranking, and the candidates
are ranked by the decoded-data terms only.

**Why it matters.** The synthetic data's marginal scale per latent dimension is imposed after sampling rather than
learned, and the score's latent term, meant as a guardrail against drifting latents, cannot detect a drift that
step 2 has already corrected.

**Decide:** keep these corrections (and drop or keep the latent term of the score), or remove some of them and
compute the latent term before the rescaling. Either changes the search and every later result.

### 25. The decoded tables of the pipeline are not all decoded the same way
**What the code does.** The step `evaluate_stages` scores five decoded tables against the real data. They are decoded
with three different rules:
- `check_categorical_vae`: categories and ordinal levels are the most probable class (argmax, `_pick_categories` and
  `_pick_levels` in `deepsynth/vae_cat/reconstruct.py`);
- `check_baseline` and `check_fusion`: `sample_cats=False, sample_ords=False` (`check_picking` in
  `deepsynth/fusion/decode.py`): categories are the most probable class, ordinal levels the rounded expected level
  (`decode_latents` in `deepsynth/vae_cat/decode.py`);
- `decode_synthetic`: the `decoding` settings of the config (`decode_synthetic` in `deepsynth/fusion/decode.py`); in
  the config of the reference run, categories and ordinal levels are drawn from the softmax, at temperature 1.5.

This is the behaviour with `decoding.checks_draw: false` (the value of `run.config.example.yaml`); see the end of
this note for `true`.

**What was seen** (a reference run on real data, scored with `evaluate_stages`):

| Stage | Categorical JSD | Continuous Wasserstein | Correlation Frobenius (norm.) | MMD² | Fréchet |
|---|---|---|---|---|---|
| Categorical VAE | 0.0093 | n/a | n/a | n/a | n/a |
| Continuous VAE | n/a | 0.1339 | n/a | n/a | n/a |
| Both VAEs, no fusion | 0.0120 | 0.1339 | 0.0891 | 0.00355 | 3.095 |
| With fusion | 0.0121 | 0.1341 | 0.0888 | 0.00350 | 3.078 |
| Final synthetic data | 0.0080 | 0.1943 | 0.1032 | 0.00416 | 4.772 |

The final row equals the scores of `evaluate_fidelity` in that run's log. Two categorical results come from the
decoding rule, not from the stage:
- the categorical JSD of the categorical VAE alone (0.0093) differs from that of both VAEs without fusion (0.0120),
  although the categorical part is decoded from the same latents: only the ordinal rule differs;
- the final synthetic data has a lower categorical JSD (0.0080) than the reconstructions of the real patients
  (0.0120): taking the most probable class can make the rare categories rarer than in the real data, while drawing
  from the softmax keeps them.

The continuous scores are not affected, checked in the code: all five tables draw their continuous values the same
way, a mixture component by its weight then a value inside it, with no temperature and whatever the `decoding`
settings (`_write_decoded` in `deepsynth/vae_continue/reconstruct.py` for `check_continuous_vae`, `decode_latents` in
`deepsynth/vae_continue/decode.py` for the joint checks and the final table). The continuous VAE alone and
both VAEs without fusion also give the same Wasserstein distance (0.1339). In this run, the fusion changes almost
nothing, and the diffusion adds the main loss on the continuous columns (0.134 → 0.194), the correlations
(0.089 → 0.103) and the global scores. (The continuous rows still decode random draws of the latents, see §26.)

**Why it matters.** The categorical scores of two rows can only be compared if the two tables are decoded with the
same rule; today they are not.

**Decide:** keep the checks as they are and read the categorical rows with this in mind; or decode the checks with
one rule (the `decoding` settings of the config, or the most probable class everywhere). That changes only the check
tables and their stage scores: nothing else reads them, so the synthetic data stays the same.

**To try it before deciding:** the setting `decoding.checks_draw` (false by default, which gives the reference results).
With `true`, the three checks that decode categorical and ordinal columns (`check_categorical_vae`, `check_baseline`,
`check_fusion`) pick those values with the `decoding` settings, as the final table does. How to run it on a copy of an
existing experiment, without training anything: `docs/modules/DIAGNOSTIC.md`, "The setting `decoding.checks_draw`".

### 26. ⚠ HIGH IMPACT: the continuous latents are random draws, not the encoder's means
**What the code does.** For each patient and each latent dimension, the encoder of a VAE gives a mean μ and a spread
σ. The two VAEs do not save the same thing:
- the categorical VAE saves **μ** (`encode_dataset_and_save` in `deepsynth/vae_cat/model.py`);
- the continuous VAE saves **one random draw z = μ + σ × noise** (`encode_dataset_and_save` in
  `deepsynth/vae_continue/model.py`).

Every later step uses these saved files as they are (`encode_joint_latents` in `deepsynth/fusion/encode.py`): the
fusion trains on them,
the joint latents are built from them, and the diffusion learns to generate the joint latents. `check_continuous_vae`
and the two joint checks decode the same saved draws. Before the fusion and the diffusion, each latent dimension is
also divided by its spread over the patients (`encode_joint_latents`).

This adds to §14: the saved continuous latents were made by the model of the **last** epoch, while every decoding uses
the checkpoint of the **best** epoch.

**What was seen** (a reference run on real data, checked with the step `evaluate_latents`):
- Both VAEs have 256 latent dimensions, and none is dead at the threshold 0.05: the KL per dimension goes from 0.29
  to 1.40 (median 0.68) for the categorical VAE, and from 0.96 to 4.69 (median 2.02) for the continuous VAE.
- Categorical VAE: the means re-encoded from its checkpoint are identical, bit for bit, to its saved latent file.
- Continuous VAE: the saved file is on average 1.36 σ away from the means of the checkpoint. One draw from the same
  weights would be 0.80 σ away on average; the extra distance comes from the different weights of §14.
- Size of the noise of the draw, for the continuous VAE: σ is 15 % of the spread of μ between patients on a typical
  dimension (median), and up to 52 % on the worst one. So the draw blurs each patient's position by a small but
  real amount, fixed once (one draw per patient, never redrawn).

**Why it matters.**
1. **The two halves of the joint latents are different quantities.** The categorical half is the patient's position;
   the continuous half is the position plus noise. The fusion learns how the two halves relate, and the diffusion
   learns their joint distribution, on this mixed representation.
2. **The continuous checks and their stage scores include that noise.** `reconstructed_cont.csv`,
   `reconstructed_nocross.csv` and `reconstructed_joint.csv` decode the draws, not the means, so the "Quality at each
   stage" rows measure the VAE plus one draw of noise.
3. **Dead dimensions would become noise for the diffusion.** A dead continuous dimension saves pure N(0, 1) noise; a
   dead categorical dimension saves almost-constant means, whose tiny variations the division by the spread scales up
   to spread 1. In both cases the diffusion would learn a dimension the decoder ignores. The reference run has no dead
   dimension, so this is a risk for other runs, which the report's "Latent spaces of the VAEs" section now shows.
4. **Neither choice is wrong in itself.** Learning from draws of the encoder is a valid modelling choice (the decoder
   is trained on draws). The problem is that the two VAEs are treated differently, that the choice is not stated, and
   that the encoder that made the saved continuous latents is not the one paired with the decoder (§14).

**Decide:**
- **(A)** save μ for the continuous VAE too, as the categorical VAE does: both halves are positions, nothing random;
- **(B)** use draws for both VAEs: both halves are positions plus noise;
- **(C)** keep it as it is, and state it in the article and the docs.

(A) and (B) change the fusion, the diffusion and every later result. Decide it together with §14, so that the saved
latents and the decoder come from the same weights.

---

### 27. The quantile transform sends some minimum and maximum values to ±5.2

**What the code does.** `build_dataset` turns each continuous (and time) column into a normal score with
scikit-learn's `QuantileTransformer(output_distribution="normal")`, on float32 values. It turns a value into a
rank fraction u (0 = smallest, 1 = largest), then into z = Φ⁻¹(u), and caps z at ±5.199
(`sklearn/preprocessing/_data.py`, `_transform_col`; `BOUNDS_THRESHOLD = 1e-7`):

```python
lower_bounds_idx = X_col - BOUNDS_THRESHOLD < lower_bound_x        # value "equal" to the fitted minimum
upper_bounds_idx = X_col + BOUNDS_THRESHOLD > upper_bound_x        # value "equal" to the fitted maximum
X_col[upper_bounds_idx] = upper_bound_y                            # u = 1
X_col[lower_bounds_idx] = lower_bound_y                            # u = 0
X_col = np.clip(stats.norm.ppf(X_col), -5.199, +5.199)
```

**When a value lands on ±5.199** (checked on made-up numbers, scikit-learn, float32, about 2,000 rows, 1,000 quantiles):

| Case | Normal score |
|---|---|
| a single row holds the column's minimum or maximum (any value) | ±5.199 |
| many rows tied at a minimum close to 0 (below about 2–4) | all at −5.199: in float32, `x − 1e-7` rounds below `x` only for small `x` |
| many rows tied at a larger minimum or maximum | the middle of the tie (e.g. −3.3, −2.5): no artefact |
| a constant column | all at −5.199 |

**Consequences.** The most extreme row of most columns sits 1.5–2 standard deviations beyond its neighbour, an
artificial outlier no smooth model reproduces. Columns whose lowest value is a small number held by many rows (e.g.
a duration or count where many rows are 0) get a large pile at −5.199. A constant column becomes −5.199 everywhere.
`deepsynth.analysis.bound_counts` measures the share of rows on ±5.199 per column of an experiment.

**Possible fix.** A mid-rank normal score: u = (rank − 0.5) / n, ties get their average rank, z = Φ⁻¹(u). It does
not depend on float rounding. The ends never reach 0 or 1: for n = 250 the largest value maps to ≈ +2.9, for
n = 2,000 to ≈ +3.5. A tie holding 25 % of the rows at the bottom gets ≈ −1.15; a constant column gets 0. The order
of the rows is unchanged and the inverse transform maps back into the observed range.

**Status.** Implemented as an option: `preprocessing.normal_score` (`deepsynth/preprocessing/normal_score.py`):
- `sklearn_quantile`: scikit-learn's transform for every column; it reproduces the runs made before the setting;
- `mid_rank`: the mid-rank normal score above, for every column;
- `auto` (the value of `run.config.example.yaml`): per column, `sklearn_quantile`, switched to `mid_rank` only for the
  columns where it puts patients on ±5.2 (listed in `processed/normal_scores.json` and in the report).

**Decide:** which of the three to use for the article, and state it. Any value other than `sklearn_quantile` changes
the processed data and every later result. History of the change: `docs/EXTREMITIES_BRANCH_HISTORY.md`.
