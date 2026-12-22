# Plan: preprocessing fixes

Rewritten from scratch on 2026-12-22. Owner: Engin. For a coding agent working in this repository.
After this plan: the tail losses (`docs/TAIL_GUIDING_OBJECTIVES_PLAN.md`).

**Goal.** The data must go into the models and come back out without being damaged, so that what the reports show is
what the models really learned.

**Already decided (Engin).** Keep the smaller latent and the wider denoiser. No percentile clip
(`clip_percentiles: [0, 100]`). Constant columns are not trained but are written back in the output. Columns
dominated by one value are kept and trained.

## Rules for the coding agent

1. Read `rules.md` and `CLAUDE.md`. Never open a data file. Explain each step and wait for Engin's approval before coding.
2. One pull request per step, in the order below. Tests use made-up data only.
3. No column name, value or threshold of a real dataset in code, tests or docs.
4. A new setting goes in `run.config.example.yaml`, `tests/fixtures/pipeline.config.yaml`, every config of the
   repository, and `deepsynth/config.py`. Its default keeps today's behaviour.

## Overview

| Step | What is wrong | Fix |
|---|---|---|
| 1 | Mid-rank scores are converted back to wrong values | Return the real value whose range holds the score |
| 2 | The tail metric counts 40.999999 as "below 41" | Compare with a small tolerance |
| 3 | The decoder shrinks all continuous latents by a fixed rule | A switch to turn the rule off |
| 4 | Existing runs were judged with these three problems | Decode and score them again, without training |
| 5 | "Missing" does not mean the same thing everywhere | One definition, from the user's config |
| 6 | Constant and dominated columns disappear | One function with three clear rules |
| 7 | Items with few levels are treated as continuous | Warn; the user retypes them as ordinal |
| 8 | One VAE pushes its KL weight in the wrong direction | A switch for the sign |

Steps 1 to 4 come first: until they are done, no tail result can be trusted.

---

## Part A: repair the conversion, the metric and the decoder

### Step 1. Converting scores back to real values (bug)

**Where:** `MidRankNormalTransformer.inverse_transform`, `deepsynth/preprocessing/normal_score.py`.

**Problem.** Example with 100 patients: 26 answer 0, 4 answer 1. All the 0s get the score −1.13 and all the 1s get
−0.58. The model generates −0.85. This score is inside the lowest 26 %, so the value should be 0. The code draws a
straight line between the two scores and returns 0.51. Only about 13 patients come back as 0 instead of 26.

**Fix.** Each real value owns a range of ranks: here 0 owns 0–26 %, 1 owns 26–30 %, and so on. To convert a score z back:
1. compute its rank p = Φ(z) (Φ = the normal curve's cumulative share);
2. return the value whose range contains p, i.e. the first value whose upper limit is ≥ p.

`transform` does not change. The upper limits come from the saved scores, so transformers saved by earlier runs work
too: with p_j = Φ(score_j), `upper_1 = 2·p_1` and `upper_j = 2·p_j − upper_{j−1}`. Set the last one to 1.

**Consequence to know.** The output holds only values that exist in the real data. Integers stay integers. A rare
exact value can also be repeated: see "Open decisions".

**Documentation, same pull request.** `docs/modules/PREPROCESSING.md` shows real column names with their shares, which
`rules.md` (Rule 2) forbids. Replace them with made-up names and numbers, and describe the new conversion there.

**Tests.** Replace the test that expects interpolation in `inverse_transform`. Add:
- training values come back exactly equal, not "almost equal";
- 200,000 random normal scores on a column with a 26 % floor: 26 % come back at the floor (± 1 point);
- the same on a column where one value holds 98 % of the rows;
- a transformer saved before the fix gives the same result as a new one; missing stays missing.

*Checked on made-up data with a prototype: floors of 27 %, 61 % and 98 % came back at 27 %, 61 % and 98 %.*

### Step 2. The tail metric and tiny rounding differences (bug)

**Where:** `_beyond`, `deepsynth/evaluation/tails.py` (used by `real_tail_share` and `tail_mass_ratio`).

**Problem.** 3 patients are below 41 and 10 are exactly 41. The metric counts patients below 41: 3. If 41 comes back as
40.999999, it counts 13, and the ratio is 4.3 although nothing changed.

**Fix.** A value counts as beyond the threshold only if it passes it by more than a tolerance of 0.00001 × the standard
deviation of the real column. Use the same tolerance for the real and the synthetic values.

**Tests.** The example above gives a ratio of 1; a value clearly beyond still counts; a constant column does not fail.
On real data converted to scores and back, every ratio is 1.00 with both transforms.

### Step 3. The decoder's shrinking rule (switch)

**Where:** `decode_continuous_latents`, `deepsynth/vae_continue/decode.py`.

**What the rule does.** It computes one number: the standard deviation of all continuous latent values together, all
patients and all dimensions. If it is above 1.2, it divides every latent value by it. The number 1.2 is fixed in the
code, with no recorded justification. The comment that came with it says that the diffusion tends to generate latents
with too much variance.

**Problem.** It also fires on the latents of real patients, before any diffusion. In the smaller-latent runs the number
was 1.226 for the real patients themselves, so all latents were multiplied by 0.82 and extreme patients moved to the middle.

**Fix.** New key `decoding.cont_std_max`: a number, or `null` = no shrinking. Default `1.2` = today. New runs use `null`.
`deepsynth/fusion/decode.py` has a similar rule (limit 1.5 × the training spread): new key
`decoding.block_std_max_ratio`, default `1.5`, `null` = off. It did not fire on the smaller-latent runs' real latents;
leave it at its default.

**Tests.** `1.2` gives the same output as today; `null` passes the latents unchanged; the log says if a rule fired.

### Step 4. Score the existing runs again (no training)

Work on **copies** of the experiment folders. Engin runs the commands.

| Copy of | Setting | What it tells |
|---|---|---|
| the smaller latent + wider denoiser run | `cont_std_max: null` | the real tail quality of the chosen base |
| the same run with `normal_score: auto` | `cont_std_max: null` | whether better scores help, once converted back correctly |

For each copy: `check_baseline`, `check_fusion`, `decode_synthetic`, then the evaluation steps and the report.
Repeat `decode_synthetic` and `evaluate_tails` with three values of `decoding.seed`, to see how much the scores move by chance.

**Limit.** The diffusion settings of the base run were chosen while the shrinking rule was active. This step
does not redo that choice.

**Stop here and decide with Engin** before Part B.

---

## Part B: which columns are trained, and what the output contains

### Step 5. One definition of "missing"

**Problem.** `-1` is missing for some rules and a normal value for others, and it is written in the code. In another
dataset, `-1` can be a real measurement.

**Fix.** New key `input.missing_values`: the missing codes for each type, given by the user, e.g.
`{cat: ["<code>"], ord: ["<code>"], continue: [], heure: []}`. Empty cells and `#NOM?` are always missing. Codes are
compared as numbers when both sides are numbers (`-1` and `-1.0` are the same), otherwise as text.

One function decides what is missing. Everything in `build_dataset.py` calls it: the missing-share filter, the column
rules, `encode_categorical`, `encode_ordinal` and the continuous columns. `infer_data_types` uses the same function.

Default `legacy` = today's behaviour. The internal code `-1` in the processed dataset does not change.

**Tests.** A code listed for `cat` is missing in every rule for a `cat` column and a value for a `continue` column;
`legacy` gives an identical processed dataset; an unknown type is refused.

### Step 6. The column rules

New key `preprocessing.column_rules: legacy | v2` (default `legacy` = today). With `v2`, one function looks at each
column **once, on the final table** (after the visit filter, the join and the conversion to numbers), in this order:

| Order | The column has | Training | Output |
|---|---|---|---|
| 1 | too few observed values | no | absent, listed in the report |
| 2 | one single observed value | no | written back with that value |
| 3 | anything else, even 99 % one value | yes | generated |

- **Too few** = missing share above `max_missing`, or fewer observed rows than the new key
  `preprocessing.min_observed` (a number chosen by the user, or `null`). Example: 5 % observed is 5,000 patients out of 100,000,
  but only 25 out of 500.
- **Written back, no missing rows:** the value for every synthetic patient.
- **Written back, some missing rows:** a yes/no column `<name>__observed` is trained with the categorical columns. The
  output has the value where it says yes, and is empty where it says no. This column is never in the output.
- `v2` does not use `max_dominance` or `continuous_dominance`. Remove `continuous_dominance` once `v2` is in use.
- `load_raw_continuous` must use the same function; otherwise `evaluate_tails` stops because its columns differ.
- `build_dataset` stops with a clear error if a conditioning column falls under rule 1 or 2.
- A time column (`heure`) is judged before it is split into its two parts.

**Rare categories.** Today categories are drawn at temperature 1.5, which makes rare ones more frequent: a predicted
1 % becomes 4.5 %. Runs with `v2` use `cat_temp: 1.0` and `ord_temp: 1.0` (these settings exist already).

**Scores.** The main scores use only the trained columns the user knows: no written-back column, no `__observed` column.
A second set, "all output columns", includes the written-back ones. A written-back column is always perfect, so
it must not improve the main scores.

**Log and report.** One line per column under rule 1 or 2: name, rule, number of observed rows. Never a value
(`filter_dominant` prints one today: fix it). The report has one table, "Columns not learned by the model".

**Tests.** Each rule for each type; a column that is well filled before the join but nearly empty after it falls under rule 1; a
99 % column is trained; the output has the right columns and no `__observed`; adding a constant column without missing
rows does not change the main scores; `legacy` gives an identical processed dataset.

### Step 7. Items with few levels

**Problem.** An item with 5 possible answers typed `continue` is modelled as a smooth curve.

**Fix.** `build_dataset` warns: "continuous column X has only N distinct values; consider ord" (N ≤ 10; a count, never a
value). Nothing changes automatically: Engin decides per column and edits a copy of the types file.

**Tests.** The warning appears for 5 integer levels, not for 40.

---

## Part C: the categorical VAE's KL weight

### Step 8. The sign of the controller

**Problem.** β is the weight that pushes the latents toward a simple shape. A controller adjusts it to reach a target.
In the categorical VAE, when the latents are already below the target, β goes up and pushes them further down
(`SCIENCE_NOTES.md` §21). The continuous VAE does the opposite, which is correct.

**Fix.** New key `vae.categorical_training.beta_error_sign: target_minus_kld | kld_minus_target`. The default,
`target_minus_kld`, is today's behaviour.

Test the sign alone first. Then, in a second run, search `target_kld` in `[0.5, 1.0, 2.0]`: with the wrong sign the target was
never reached, so its current value was never really tested. The target is per latent dimension.

**Remaining difference between the two VAEs.** The continuous VAE stops changing β for its last 10 epochs; the
categorical one adjusts it until the end. This step does not change that. If β is still moving at the end of the
`beta_sign` run, add the same stop to the categorical VAE as a separate change.

**Tests.** With the new sign, a KL above the target raises β and one below lowers it; the default is identical to today.

---

## Runs

Base: smaller latent, wider denoiser, no clip, `cont_std_max: null`. The settings found by the searches are **frozen**, so
that a run changes one thing only. Three seeds per run. Each run has its config and a short README in `configs/preprocessing/<name>/`.

| Run | Change compared with the previous line |
|---|---|
| `base` | none |
| `midrank` | `normal_score: mid_rank` |
| `temp1` | `cat_temp: 1.0`, `ord_temp: 1.0` (decoding only, no training) |
| `columns` | `column_rules: v2`, `missing_values`, `min_observed` |
| `ordinal` | the reviewed types file |
| `beta_sign` | `beta_error_sign: kld_minus_target` |
| `beta_target` | the `target_kld` search |

If a run is worse than the previous line by more than the spread over the seeds, its change is not kept for the next
line. Use `mid_rank` for every column rather than `auto`: one rule is easier to explain.

**Look at:** tail ratios at 5 % and 1 %, share at the lowest and highest level, fidelity, privacy, discriminator AUC.
When the set of columns changes, compare variable by variable, not only the averages.
Results go in `docs/results/PREPROCESSING_FIXES_RESULTS.md`.

## Open decisions (Engin)

1. **Rare values and privacy.** Rule 3 keeps a category held by two patients, and step 1 can output a value that a single
   patient has. This helps the tails and increases the re-identification risk. Without patients held out of all
   training (`SCIENCE_NOTES.md` §1), that risk cannot be measured properly.
2. **Value of `min_observed`.** It is a judgement; there is no standard number.

## Not in this plan

- Moment matching, another rescaling after the diffusion: `docs/TAIL_FIDELITY_PLAN.md`, switch T4. Its effect is untested.
- The tail losses: `docs/TAIL_GUIDING_OBJECTIVES_PLAN.md`.
