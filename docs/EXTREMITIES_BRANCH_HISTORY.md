# What was changed on the branch `u/ea/extremities`, and why

Branch `u/ea/extremities`, 31 commits from 2026-12-17 to 2026-12-30, plus the uncommitted work of 2026-12-31 (last
section). It started with one question: **why does the synthetic data lose the extreme patients?** The answer turned
out to be spread over the whole pipeline: the metrics, the preprocessing, the reading of the input, both VAEs and
the decoding. This document records, for each change, the problem, the evidence, what was changed and where, how it
is tested, and what is still open.

It replaces the five plans written during the work: tail fidelity, tail-guiding objectives, preprocessing fixes,
latent size (PCA) and input and decoder fixes. Their full text stays in the git history. How each module works today
is described in `docs/modules/`; this document only says what changed and why.

**Rules followed by every change** (`../rules.md`):
- every new setting is required in the config, and has a value that reproduces the runs made before it;
- it is added to `run.config.example.yaml`, `tests/fixtures/pipeline.config.yaml` and `deepsynth/config.py`;
- tests use made-up data only;
- no column name, value or threshold of a real dataset in code, tests or docs: they belong in the user's own
  configs, under `configs/`, which git ignores.

All numbers below come from made-up data or from worked examples. Results of the runs on real data are not recorded
here.

## Contents

1. [Measuring the extremes](#1-measuring-the-extremes)
2. [Repairs before any tail result could be trusted](#2-repairs-before-any-tail-result-could-be-trusted)
3. [Which columns are trained, and what "missing" means](#3-which-columns-are-trained-and-what-missing-means)
4. [Making training and selection care about the extremes](#4-making-training-and-selection-care-about-the-extremes)
5. [Is the latent space too big?](#5-is-the-latent-space-too-big)
6. [Reading the input correctly](#6-reading-the-input-correctly)
7. [The decoder used as it was trained](#7-the-decoder-used-as-it-was-trained)
8. [Diagnostics run by hand](#8-diagnostics-run-by-hand)
9. [Decisions taken](#9-decisions-taken)
10. [Temporary settings](#10-temporary-settings)
11. [Not done yet](#11-not-done-yet)
12. [Settings added on this branch](#12-settings-added-on-this-branch)
13. [Work after the last commit](#13-work-after-the-last-commit)

---

## 1. Measuring the extremes

### The starting hypothesis

The continuous columns are turned into normal scores before any model sees them, so the models work on bell curves
by construction: the tails are not lost because the diffusion is Gaussian. They are most likely cut by parts of the
pipeline that pull values toward the middle. In order of expected impact:

| Where | What it does to the tails | Now |
|---|---|---|
| Preprocessing clip (`preprocessing.clip_percentiles`) | Values beyond the percentiles are replaced by them before training: the real extremes can never come back | Switch already existed; `[0, 100]` = no clip, chosen for new runs |
| Continuous VAE | The KL term pulls unusual patients toward the centre; the latents saved are random draws (SCIENCE_NOTES 14, 26) | Partly addressed (section 7); latent μ not done (section 11) |
| Latent clip after sampling (`diffusion.clip_low` / `clip_high`) | Cuts the generated latents | No switch yet |
| Moment matching after sampling (`diffusion/sample.py`) | Rescales each dimension to the training mean and spread | No switch yet |
| Block std rule (`fusion/decode.py`) | Shrinks a whole latent block whose spread is too large | Switch added (section 2) |
| Continuous std rule (`vae_continue/decode.py`) | Divides all continuous latents by their spread above 1.2 | Switch added (section 2) |
| x0 clamp to [-6, 6] in the reverse chain | Probably negligible | Unchanged |

### Tail metrics: the step `evaluate_tails`

*Commits 72262b1, 8a22df1 (2026-12-18).*

**Problem.** No score looked at the extremes: every fidelity score is an average over all patients.

**What was built.** `deepsynth/evaluation/tails.py`, a pipeline step after `evaluate_stages`, with a report section and
`diffusion/tail_report.html`. Per continuous column and per stage (each VAE alone, both VAEs, with fusion, final):
- **tail mass ratio**: share of synthetic patients beyond the real p1/p5/p95/p99, divided by the real share (1 = right
  tail, below 1 = thin tail), with a bootstrap 95 % interval as the noise floor;
- **quantile error** over the interquartile range, **tail Wasserstein** beyond the cut, **ordinal extremes** (share at
  the lowest and highest level), QQ points;
- the reference is the real data **before** the preprocessing clip: `load_raw_continuous` in `build_dataset.py`;
- sentences in the report, with their thresholds in the config (`tails.lost_ratio`, `stage_drop`, `heavy_ratio`,
  `large_shift`).

Settings: a new required section `tails:` (`levels`, `quantiles`, `tail_wasserstein_cut`, `bootstrap`, `worst_n`,
`seed`, and the four sentence thresholds). Method: `docs/TAIL_METRICS.html`. Tests: `tests/test_tails.py`,
`tests/test_evaluation_steps.py`.

### Tail recall and tail mass error

*Commit 669016e (2026-12-24).*

**Problem.** The ratio says whether the synthetic table has enough extreme patients, not whether the *same* patients
stay extreme after a VAE; and model selection needs one number.

**What was built** in `tails.py`:
- **tail recall** and **shrinkage**, per patient, for the four stages where each synthetic row is a real patient
  rebuilt: the share of the real extreme patients still extreme after the stage, and how far they moved toward the
  middle;
- **tail mass error** = mean over columns and sides of |log((r + 0.05) / 1.05)|, where r is the tail mass ratio: 0 when
  every tail has the real mass, larger when a tail is too thin or too heavy. It is used by the selection (section 4).

Tests: `tests/test_tail_recall.py`.

---

## 2. Repairs before any tail result could be trusted

Three faults made every earlier tail result doubtful. They were fixed first.

### The mid-rank normal score, and converting it back

*Commits 6f09ca8, af4a0d8, 1ecc740, 12d34c5 (2026-12-22). SCIENCE_NOTES 27.*

**Problem 1.** scikit-learn's quantile transform can send the lowest and highest values of a column, and a floor of
tied values, to exactly ±5.199, far beyond the other values (`bound_counts`, section 8, measures it).

**Fix.** `MidRankNormalTransformer` in `deepsynth/preprocessing/normal_score.py`: each value gets the score of the
middle of its range of ranks. Setting `preprocessing.normal_score: sklearn_quantile | mid_rank | auto`
(`sklearn_quantile` reproduces the old runs; `auto` uses the mid-rank score only where the old one hits the bounds).
The choice of each column is saved in `processed/normal_scores.json` and shown in the report.

**Problem 2.** The first inverse drew a straight line between scores. Example: 26 of 100 patients answer 0 and 4
answer 1; a generated score inside the lowest 26 % came back as 0.51 instead of 0, so only about half of the floor
came back.

**Fix.** Each real value owns a range of ranks; a score z gives the rank p = Φ(z), and the value returned is the one
whose range contains p. The ranges are rebuilt from the saved scores, so transformers saved by earlier runs work too.
The output holds only values of the real data: integers stay integers. Checked on made-up data: floors of 27 %, 61 %
and 98 % came back at 27 %, 61 % and 98 %.

Tests: `tests/test_normal_score.py`.

### The tail metric and tiny rounding differences

*Commit f56f282 (2026-12-22).*

**Problem.** 3 patients below 41 and 10 at exactly 41. If 41 came back as 40.999999, the metric counted 13 below 41
and gave a ratio of 4.3 although nothing had changed.

**Fix.** In `_beyond` (`tails.py`), a value counts as beyond a threshold only if it passes it by more than
1e-5 × the standard deviation of the real column + 1e-6 × |threshold|, for the real and the synthetic values alike.
Tests: `tests/test_tails.py`.

### The decoder's shrinking rules, made switchable

*Commit 8d1d941 (2026-12-22).*

**Problem.** `decode_continuous_latents` divided all continuous latents by their global standard deviation when it was
above 1.2. The number had no recorded justification, and the rule also fired on the latents of **real** patients,
before any diffusion: extreme patients were moved to the middle. `fusion/decode.py` has a similar rule per block
(limit 1.5 × the training spread).

**Fix.** `decoding.cont_std_max` (number, or `null` = off; `1.2` = as before) and `decoding.block_std_max_ratio`
(`null` = off; `1.5` = as before). The log says whether each rule fired. New runs use `cont_std_max: null`.
Tests: `tests/test_latent_shrink.py`.

### Scoring the earlier runs again

Planned: decode and score copies of the earlier runs with the repairs above, without training, with three decoding
seeds. Limit: the diffusion settings of those runs were chosen while the shrinking rule was active. No record of these
runs is kept in the repository.

---

## 3. Which columns are trained, and what "missing" means

### One definition of "missing"

*Commit 2f0d44d (2026-12-23).*

**Problem.** `-1` was missing for some rules and a normal value for others, and it was written in the code. In
another dataset `-1` can be a real measurement.

**Fix.** `input.missing_values`: the missing codes of each type (`cat`, `ord`, `continue`, `heure`), given by the
user. Empty cells, blank cells and `#NOM?` are always missing; codes are compared as numbers when both sides are
numbers (`-1`, `-1.0` and ` -1 ` are the same). One module decides what is missing for every rule:
`deepsynth/preprocessing/missing_values.py`. `infer_data_types` takes `--missing-code`.

There is no `legacy` value. `cat: -1, ord: -1, continue: [], heure: []` gives the old processed dataset except for
three corrections, listed in `docs/modules/PREPROCESSING.md`.

Tests: `tests/test_missing_values.py`, `tests/test_infer_data_types.py`.

### The column training rules

*Commits b79b1cf (2026-12-22), f16aed9 (2026-12-24).*

**Problem.** Constant columns and columns dominated by one value disappeared from the output.

**Fix.** `preprocessing.column_rules: drop_dominant | keep_dominant` (`deepsynth/preprocessing/column_rules.py`).
`drop_dominant` gives the old processed dataset byte for byte. `keep_dominant` looks at each column once, on the final
table:

| The column has | Trained | In the output |
|---|---|---|
| too few observed values (`max_missing`, or fewer than `preprocessing.min_observed`) | no | absent, listed in the report |
| one single observed value | no | written back with that value |
| anything else, even 99 % one value | yes | generated |

A constant column with missing cells gets a helper yes/no column `<name>__observed`, trained with the categorical
columns and never written in the output. The main scores leave out written-back columns, which would otherwise always
look perfect. The report has a table "Columns not learned by the model".

An earlier step of the same work, `preprocessing.continuous_dominance: keep | drop`, decides whether a continuous
column dominated by one value is dropped under `drop_dominant`. Tests: `tests/test_column_rules.py`,
`tests/test_continuous_dominance.py`.

### Items with few levels

*Commit 9276ba9 (2026-12-24).*

**Problem.** An item with 5 possible answers typed `continue` is modelled as a smooth curve.

**Fix.** `build_dataset` warns for a continuous column with 2 to 10 distinct values (a count, never a value), lists
them in `metadata.json` (`few_level_continuous`) and in the report. Nothing changes automatically: the user retypes
the column in a copy of the types file. Tests: `tests/test_few_levels.py`.

### The sign of the categorical VAE's KL controller

*Commit 2064e55 (2026-12-24). SCIENCE_NOTES 21.*

**Problem.** A controller adjusts β to bring the KL toward `target_kld`. In the categorical VAE, a KL already below
the target raised β and pushed it further down; the continuous VAE does the opposite.

**Fix.** `vae.categorical_training.beta_error_sign: target_minus_kld` (as before) or `kld_minus_target`
(`update_beta` in `vae_cat/model.py`). With the old sign the target was never reached, so its value was never really
tested: a `target_kld` search is planned (section 11). Tests: `tests/test_beta_controller.py`.

---

## 4. Making training and selection care about the extremes

**Why.** Every loss and every selection score is an average over all patients. The outer 5 % of a column is about
5 % of those averages, so nothing pushed the models to get it right. On a reference run, the outer-5 % ratio was
about 1 after the VAEs and clearly below 1 in the final data; a guidance of 1.0 did not change it; the two std rules
never fired. Three levels, from the cheapest: selection, reweighting, a loss term.

### Selection: the diffusion search and the denoiser width

*Commit 3466709 (2026-12-24).*

- `diffusion.score_tail_weight` (0 = off) adds the tail mass error of the decoded data, at `diffusion.score_tail_levels`,
  to the search score. The error of each candidate is saved.
- `diffusion.search.hidden_layers` is now a list of candidate denoisers (each a list of layer widths), searched like
  the other settings; `diffusion.fallback.hidden_layers` is used when the search is skipped.

Code: `diffusion/search.py`, `diffusion/run.py`, `utils/search_grid.py`. Tests: `tests/test_diffusion_search_tails.py`.

### Selection: the continuous VAE search

*Commit aa34a25 (2026-12-28).*

- `vae.continuous_score.tail_weight` (0 = off) and `tail_levels` add the tail mass error to the VAE search score.
- `vae.continuous_score.decoded_values: mean | draw`: the score was computed on the mixture means, which have no
  tails at all; `draw` scores one drawn value, as the final decoding gives.

Code: `vae_continue/search.py`, `utils/score_config.py`. Tests: `tests/test_vae_score_tails.py`.

### Reweighting: extreme patients drawn more often in diffusion training

*Commit 2b4c8ff (2026-12-24).*

Each patient gets e = the number of continuous columns where they are beyond the real p5 or p95 (ordinal columns at
their lowest or highest level, with `include_ordinal`). Training batches draw patient i with weight
1 + α × min(e_i, cap). Example with α = 1, cap = 3: a patient extreme on 2 columns is drawn 3 times as often.

Settings `diffusion.tail_weighting.alpha` (0 = uniform batches, as before), `cap`, `level`, `include_ordinal`. Code:
`deepsynth/diffusion/tail_weighting.py`, `weighted_batches` in `diffusion/train.py`; used by the search and the final
run alike. Tests: `tests/test_tail_weighting.py`.

**Risk.** The model learns a distribution where extreme patients are over-represented by exactly the weights, so α
must be calibrated (keep the one whose tail ratios are closest to 1, the other scores unchanged). Extreme patients are
also the easiest to memorise: watch the privacy scores, and get a patient holdout (SCIENCE_NOTES 1) before trusting
a gain. Debiasing at generation is not done (section 11).

### A loss term: quantile matching in the continuous VAE

*Commit c733c95 (2026-12-28).*

For each batch and column, one value per patient is drawn from the decoder's mixture with the differentiable sampling
of the correlation loss (Gumbel-softmax). The drawn and the real values are sorted, and the loss is
Σ_k w_k (drawn_(k) − real_(k))², with a larger weight on the outer ranks: a 1-D Wasserstein-2 tilted toward the tails.

Settings in `vae.continuous_training`: `quantile_loss_weight` (0 = off), `quantile_tail_share`, `quantile_tail_boost`.
Code: `quantile_matching_loss` in `vae_continue/model.py`; its value per epoch is printed in the log. With small
batches the outer ranks hold only a few values each, so the term is noisy. Tests: `tests/test_quantile_loss.py`.

---

## 5. Is the latent space too big?

*Commit 5012352 (2026-12-21), touched in 22cf4fb.*

**Question.** Each patient is turned into a few hundred latent numbers, learned from a few thousand patients. If the
patients really vary along far fewer directions, most of those numbers are redundant or noise: they make the
diffusion's job harder, and the sparse extremes are the first thing it smooths away. And the continuous VAE saves one
random draw z = μ + σ·ε per patient, not μ (SCIENCE_NOTES 26): how much of it is ε?

**What was built.** `deepsynth/analysis/latent_pca.py`, run by hand (section 8): the explained-variance curve, the
components needed for 80/90/95/99 %, the effective dimension compared with noise of the same shape, the noise share
of the saved draws, and a check of whether the generated latents reach the outer shell of the real ones (fitted on
half of the real patients, scored on the other half). Tests: `tests/test_latent_pca.py`.

**How to read it.**

| Result for a block | Meaning | Next |
|---|---|---|
| 95 % at a few dozen components, effective dimension far below the size | the size is mostly redundant | a smaller latent |
| many dimensions with a noise share above 0.5 | the saved draws are mostly noise | save μ (not done: section 11) |
| curve close to the noise reference | the space holds noise, not structure | both of the above |
| 95 % needs most of the components, far from noise | the space is really used | keep the size, look elsewhere |
| generated 95th / 99th percentiles of the shell check below the real ones | the diffusion makes too few atypical latents | — |

A smaller continuous latent was kept for the later runs (section 9).

---

## 6. Reading the input correctly

The runs on real data showed that values were lost or wrongly coded **before** any model saw them.

**Scope.** Cleaning the data is the job of the quality control done before DeepSynth, not DeepSynth's. Two of the
settings below are temporary (section 10): they exist so that one comparison could be run on the same uncleaned input
as the earlier runs.

### Missing codes per column

*Commit f4f061c (2026-12-28).*

**Problem.** A code such as 0 can mean "not assessed" in one column and be a normal answer in another column of the
same type. A code such as 9999 ("does not know") read as a value becomes the most extreme value of its column, and is
generated.

**Fix.** `input.missing_values.columns`: codes for single columns, added to the codes of their type
(`columns: {}` = as before). Codes can be numbers or texts.
- `codes_for(missing_values, column_type, column)` takes the column, so no caller can forget it;
  `missing_values_from_config` reads the nested mapping (the generic config reader reads one level only);
- the functions that took one set of codes per type (`filter_dominant`, `encode_categorical`, `encode_ordinal`,
  `continuous_to_numeric`) look up the codes of each column;
- a listed column that is not in the input stops `read_input` (`check_column_codes`), naming the columns of the
  config only;
- `infer_data_types --column-missing-code COLUMN=CODE`.

Tests: `tests/test_missing_values.py`, `tests/test_continuous_dominance.py`, `tests/test_infer_data_types.py`.

### Text answers that mean a number (temporary)

*Commits 15ae020 (2026-12-29), ed28642 (2026-12-30).*

**Problem.** Three cases, all silent:

| Cell | Type | Before | Damage |
|---|---|---|---|
| `>60` | continue | read as missing | the most extreme patients are deleted |
| `0 = never`, `1`, …, `10` | ord | levels sorted as text: 0, 1, 10, 2 | wrong order |
| `unknown` | ord | the highest level | false extremes |

**Fix.** `deepsynth/preprocessing/text_to_number.py`, one reader shared by `build_dataset`, `load_raw_continuous`,
`score_formula` and `text_answers`:
- `input.text_to_number` (TEMPORARY): the number of each text answer, per column. It also gives the order of a
  purely textual ordinal column. A text that means "unknown" goes in the missing codes instead. `decode_dataset`
  writes the text back, unless the real data also held that number written as a number;
- several spellings of one answer can share a number (`"71-80"` and `"71 - 80"`): the first one listed that the data
  holds is written back (`written_back_texts`). At first this was refused, until real data had such spellings;
- `input.decimal_comma` (TEMPORARY): `0,85` is 0.85 in number columns;
- `input.unread_text: legacy | stop`: what to do with a text still in a number column. `stop` stops `build_dataset`
  and names the columns with their number of cells, never the texts. New runs use `stop`. This one stays: it only
  alerts.

**One definition of "a number".** A text is a number exactly when pandas reads it as one (`read_as_number` in
`missing_values.py`), as `build_dataset` reads the cells. Python's `float()` reads `"90_81"` as 9081, pandas does not:
such a cell was refused as a text answer and could not be matched as a missing code either.

The helper `python -m deepsynth.analysis.text_answers --config <config>` prints the texts left in number columns with
their counts, in the terminal only. It prints cell values: **the data owner runs it, never an agent.**

Tests: `tests/test_text_to_number.py`, `tests/test_missing_values.py`.

### Totals computed after generation (temporary)

*Commit 8634cc3 (2026-12-29).*

**Problem.** A total score generated next to its items does not match them.

**Fix.** `decoding.derived_columns` (TEMPORARY): total = constant + Σ weight × item, with a value map for text items.
The total keeps its type but is not trained; it is computed from the decoded items and written in
`synthetic_data_decoded.csv` only (missing if an item is missing).
- `build_dataset` checks the formula at the start, on the values as read: it stops if a total or an item is not a
  typed column, if an item is dropped before training, if a text cell has no value, or if a real patient does not match
  the formula (tolerance 1e-6). It gives the share of patients that match, never a value. `score_formula` finds the
  weights beforehand;
- refused in the config: a total among its own items, a total used as an item, a total that is a conditioning column;
- every existing score is unchanged: the totals are in none of them. A separate report section, "Totals computed after
  generation", compares the real and synthetic totals (distributions, extremes, correlation with each item), from
  `processed/derived_totals_real.csv` and `diffusion/derived_totals_synthetic.csv`.

Code: `deepsynth/preprocessing/derived_columns.py`, `deepsynth/report/derived_totals.py`, `fusion/decode.py`. A stored
total that matches its items for only part of the patients stops the run: it is a data error, and the total is left
untyped (`ignore`) until it is corrected upstream. Tests: `tests/test_derived_columns.py`.

---

## 7. The decoder used as it was trained

### The missing cells first, then the values

*Commit 49831b1 (2026-12-29). SCIENCE_NOTES 22.*

**Problem.** The continuous decoder is trained with the latent and the **real** pattern of missing cells. It was used
with something else: "nothing is missing" when generating and checking, "everything is missing" in the fusion. With
the real latents of the real patients, giving back the right pattern removed about half of the error of the
distributions. Second problem: the head that predicts the missing cells also read the pattern, so it learned to copy
it.

**Fix.** `vae.continuous_training.missing_head_input`:
- `latent_and_pattern` (as before);
- `latent`: the missing-cell head reads the latent only (`dec_mask_latent`). Decoding then follows the order of
  training (`decode_with_predicted_pattern` in `vae_continue/model.py`, used by `decode.py` and `reconstruct.py`):
  the probability that each cell has a value, from the latent; in each column the round(real share × patients) most
  probable cells are observed (`observed_cells`); the decoder runs with that pattern; the other cells are missing.
  The fusion gets the real pattern of the real patients, for its target and each batch.

The choice is read from the checkpoint (`utils/vae_rebuild.py`): an old checkpoint is decoded as before. New runs use
`latent`. Tests: `tests/test_missing_head_input.py`.

### A continuous VAE that remembers every column

*Commit 96c4262 (2026-12-30).*

**Problem.** The model copied a few columns almost perfectly and neglected the others, and which ones changed with the
seed. Three causes:
1. **No minimum width.** The likelihood rewards narrower and narrower bell curves, so the model gains more by copying
   a few columns than by learning the others. That free widths give an unbounded likelihood is known (Mattei &
   Frellsen 2018, arXiv:1802.04826); that it causes this neglect is our explanation, supported by the test below.
2. **Every cell weighs the same**, so a column with 10 % observed counts ten times less than a full one.
3. **Training stopped too early**: with 60 epochs the validation loss was often still going down.

**Fix.** In `vae.continuous_training`:
- `min_component_std`: width = exp(log width) + minimum, in normal scores, inside `decode_from_latent`, so training,
  checks and generation use the same width. Saved in the checkpoint (`saved_min_component_std`) when above 0.
  `0` = as before;
- `reconstruction_average: cells` (as before) or `columns`: the mean of each column over its observed cells, then
  the mean over the columns, for the likelihood term in training, validation and the search score;
- more epochs: new runs use `continuous_search.epochs: [150]` and `patience: 20`.

At `0` and `cells` every output is identical to before (checked on the fake pipeline: 126 of 133 files identical; the
others are the config copy, the logs and two new columns of `run_metrics.csv`).

**Test on made-up data.** About 2,300 patients, 19 columns, 0 to 94 % missing, scored on patients not used for
training. *Match*: correlation between a patient's real value and the value drawn from their latent, averaged over
columns. *Neglected*: columns whose decoded mean has a correlation below 0.7 with the real value.

| Minimum width | Average | Epochs | Seed | Match | Neglected | Correlation error | Distance |
|---|---|---|---|---|---|---|---|
| 0 (before) | cells | 60 | 1 | 0.51 | 11 of 19 | 0.062 | 0.067 |
| 0 (before) | cells | 60 | 2 | 0.57 | 9 | 0.091 | 0.066 |
| 0 | cells | 150 | 2 | 0.63 | 8 | 0.033 | 0.063 |
| 0 | columns | 150 | 1 | 0.76 | 5 | 0.055 | 0.071 |
| 0.2 | cells | 60 | 1 | 0.67 | 7 | 0.032 | 0.085 |
| 0.2 | cells | 150 | 1 | 0.83 | 4 | 0.043 | 0.068 |
| 0.2 | cells | 150 | 2 | 0.81 | 4 | 0.040 | 0.073 |
| 0.2 | columns | 60 | 1 | 0.84 | 1 | 0.060 | 0.068 |
| **0.2** | **columns** | **150** | **1** | **0.95** | **0** | **0.023** | **0.052** |
| **0.2** | **columns** | **150** | **2** | **0.96** | **0** | **0.028** | **0.050** |

No single change was enough: the three together were. One or two trainings per line. A width that is too large blurs
the values (with `cells` and 60 epochs, 0.3 gave a distance of 0.102 against 0.067).

**Measured in every run.** `vae_continue/own_correlation.py`: `check_continuous_vae` prints, per column, the Spearman
correlation of the patient's own value with the decoded mean and with one draw; `run_metrics.csv` gets
`own_correlation_lowest_mean` and `own_correlation_lowest_draw`. It does not change the selection.
Tests: `tests/test_component_width_and_column_average.py`.

### The expected level of an ordinal column

*Commit 9b19a82 (2026-12-30). SCIENCE_NOTES 4.*

**Problem.** The ordinal head is trained and sampled as probabilities over the levels (softmax), but the correlation
losses and the fusion computed its level as a sum of sigmoids. With 4 levels and a model 99.9 % sure, the sum is 1.64
whatever the level: the fusion could not see whether an ordinal column was high or low.

**Fix.** Expected level = Σ level × probability over the real levels (the "missing" class left out, renormalised), in
one function, `deepsynth/utils/ordinal_level.py`, used by `vae_cat/model.py` and `fusion/cross_attention.py`. Setting
`vae.categorical_training.ordinal_expected_level: sigmoid_sum` (as before) or `softmax`. Fixed before more columns
became ordinal. Tests: `tests/test_ordinal_expected_level.py`.

### Temperature 1.0

Config only. `decoding.cat_temp` and `ord_temp` were 1.5, which flattens the learned probabilities: a predicted 1 %
category becomes about 4.5 %, so rare levels appear too often. New runs use 1.0. SCIENCE_NOTES 12.

---

## 8. Diagnostics run by hand

None is a pipeline step. Each reads an experiment folder and writes in `diagnostics/`, with counts, averages and
column names only. Details: `docs/modules/DIAGNOSTIC.md`.

| Tool (`deepsynth/analysis/`) | Question | Commit |
|---|---|---|
| `bound_counts` | Which columns does scikit-learn's transform send to ±5.2? | 6f09ca8, af4a0d8 |
| `latent_pca` | How many directions do the latents use, and how much is noise? | 5012352 |
| `column_structure` | Per-column structure and type checks | cb645a7 |
| `score_formula` | Which weights make a stored total equal to its items? | cb645a7 |
| `text_answers` | Which texts are left in number columns? (prints values: data owner only) | cb645a7 |
| `decoder_mask_check` | How much does the continuous decoder lose with the pattern it gets at generation? | cb645a7, then section 13 |

---

## 9. Decisions taken

- No preprocessing clip: `clip_percentiles: [0, 100]`.
- No continuous std rule: `cont_std_max: null`. The block rule stays at its default: it did not fire on real latents.
- A smaller continuous latent and a wider denoiser.
- Constant columns are written back, dominated columns are trained (`keep_dominant`).
- `mid_rank` for every column rather than `auto`: one rule is easier to explain.
- Temperature 1.0 for categories and ordinal levels.
- `unread_text: stop` for new runs.
- For new runs: the missing cells first (`missing_head_input: latent`), `min_component_std: 0.2`,
  `reconstruction_average: columns`, 150 epochs with patience 20, `ordinal_expected_level: softmax`.
- DeepSynth does not clean data: text answers, decimal commas and inconsistent totals are corrected upstream.

---

## 10. Temporary settings

| Setting | Why it exists | Removed when |
|---|---|---|
| `input.text_to_number` | compare with earlier runs on the same uncleaned input | the cleaned input is used |
| `input.decimal_comma` | same | same |
| `decoding.derived_columns` | totals typical of questionnaires; DeepSynth is meant to be generic | to be decided |
| `preprocessing.continuous_dominance` | an intermediate step of the column rules; unused under `keep_dominant` | once `keep_dominant` is used everywhere (not marked temporary in the code) |

`input.unread_text` stays: it only alerts and never changes a value. `max_dominance` is also unused under
`keep_dominant`.

---

## 11. Not done yet

**Extremes.**
- A switch to turn off the latent clip (`diffusion.clip_low` / `clip_high` refuse `null`) and moment matching (no
  setting: always on in `diffusion/sample.py`).
- A resampling tool that regenerates the latents from the trained diffusion with other generation settings, without
  retraining.
- Debiasing at generation after tail weighting: generate more patients, keep each with probability w_min / w(x).
- A diffusion loss term on the predicted clean latent: sliced Wasserstein, on the least noisy steps only (at high noise
  the best answer is an average by design). Later, possibly, a tail loss in data space through the frozen decoders.
- A larger batch, or gradient accumulation, for the quantile loss.

**VAEs.**
- `vae.continuous_training.latent_kind: sample | mean`: save μ of the best epoch instead of a draw of the last epoch
  (SCIENCE_NOTES 14, 26).
- A `target_kld` search for the categorical VAE with the corrected sign; stop changing its β in the last 10 epochs, as
  the continuous VAE does, if β still moves at the end.

**Input and decoder.**
- The run on the cleaned input, then removing `text_to_number` and `decimal_comma`.
- Replacing the stored totals by their items where the items exist (many more columns: its own comparison).
- The target of the fusion: it is computed from decoded values, so a correlation lost by a VAE is also missing from
  the target. If the correlations between the two VAEs stay weak, compute it from the real table.
- The pipeline does not pause before the diffusion: the checks of section 13 run by hand after a run.

**Data quality, before DeepSynth.**
- The same tail tests on the quality-controlled data, compared with each run's own real-versus-real ceiling, and a
  metric of clinical rules broken by the synthetic data (valid ranges, allowed levels, row rules), from a rules file
  given by the user.

**Runs and records.** The ablations (latent clip, moment matching, std rules, preprocessing clip), the α calibration
of tail weighting, the ladder of preprocessing changes run one at a time with frozen search results and three seeds,
and a table of single changes for the latest run: none has a results document in the repository.

**Open questions.**
- Rare values and privacy: written-back columns and the mid-rank inverse can output a value that only one patient
  has. It helps the tails and raises the re-identification risk, which cannot be measured properly without patients
  held out of all training (SCIENCE_NOTES 1).
- The value of `preprocessing.min_observed`: a judgement, there is no standard number.

**How a change is judged.** A change is kept when the tails move toward the real ones by more than the spread over
seeds, nothing else gets worse beyond noise (JSD, Wasserstein, correlation distance, 2- and 3-way accuracy against the
real-versus-real ceiling, MMD, Fréchet, discriminator AUC), and the privacy scores do not drop (distance to the closest
record, close-to-real share). When the set of columns or their types change, compare column by column: the averages of
two runs are then not comparable.

---

## 12. Settings added on this branch

The value in the second column reproduces the runs made before the setting.

| Setting | As before | New runs |
|---|---|---|
| `tails.*` | (new section, measurement only) | |
| `preprocessing.normal_score` | `sklearn_quantile` | `mid_rank` |
| `preprocessing.column_rules` | `drop_dominant` | `keep_dominant` |
| `preprocessing.min_observed` | `null` | user's choice |
| `preprocessing.continuous_dominance` | `keep` | (unused under `keep_dominant`) |
| `input.missing_values` (per type) | `cat: -1, ord: -1, continue: [], heure: []` (three corrections) | user's codes |
| `input.missing_values.columns` | `{}` | user's codes |
| `input.text_to_number` | `{}` | TEMPORARY |
| `input.decimal_comma` | `false` | TEMPORARY |
| `input.unread_text` | `legacy` | `stop` |
| `vae.categorical_training.beta_error_sign` | `target_minus_kld` | open (section 11) |
| `vae.categorical_training.ordinal_expected_level` | `sigmoid_sum` | `softmax` |
| `vae.continuous_training.quantile_loss_weight`, `quantile_tail_share`, `quantile_tail_boost` | `0.0` (off) | |
| `vae.continuous_training.missing_head_input` | `latent_and_pattern` | `latent` |
| `vae.continuous_training.min_component_std` | `0` | `0.2` |
| `vae.continuous_training.reconstruction_average` | `cells` | `columns` |
| `vae.continuous_score.tail_weight`, `tail_levels` | `0.0` (off) | |
| `vae.continuous_score.decoded_values` | `mean` | |
| `diffusion.search.hidden_layers`, `diffusion.fallback.hidden_layers` | one denoiser | a wider denoiser |
| `diffusion.score_tail_weight`, `score_tail_levels` | `0.0` (off) | |
| `diffusion.tail_weighting.alpha`, `cap`, `level`, `include_ordinal` | `alpha: 0.0` (uniform) | |
| `decoding.cont_std_max` | `1.2` | `null` |
| `decoding.block_std_max_ratio` | `1.5` | `1.5` |
| `decoding.derived_columns` | `{}` | TEMPORARY |

An empty "New runs" cell means no recommendation was recorded.

---

## 13. Work after the last commit

Uncommitted on 2026-12-31.

- **`decoder_mask_check` adapted to the missing cells first.** For a model with `missing_head_input: latent` it now
  decodes as the pipeline does (`predicted pattern`, the same function as `decode.py`) and compares it with the real
  pattern; older models keep their three ways. Two verdicts end its summary:
  - *missing pattern*: for the distance and the distance in values, (the pipeline's way − real pattern) ≤ the
    difference between two halves of the real patients;
  - *columns remembered*: every column's decoded mean has a correlation of at least 0.7 with the patient's own value
    (our own limit); the columns below it are named.
  It loads the checkpoint with `weights_only=True`. Tests: `tests/test_decoder_mask_check.py`.
- **Docs brought up to date** with the code, and the five plans replaced by this document.
- **Code comments corrected** where they contradicted the code: the continuous VAE returns the last epoch's model,
  not the best one (SCIENCE_NOTES 14); its encoder is a transformer block, not a ResidualMLP; the layers built but
  never used (`num_token` in the continuous VAE, `cat_token_proj` and `ord_token_proj` in the categorical one) are
  marked as kept only so that saved checkpoints keep loading.
- **Removed:** `deepsynth/analysis/fusion_analysis.py`, an old script with fixed paths that ran on import and was used
  nowhere.
