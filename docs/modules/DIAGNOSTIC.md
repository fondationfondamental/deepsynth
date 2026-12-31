# Diagnostics of a run: `deepsynth/evaluation/` (stages, latents) and `deepsynth/analysis/`

Two kinds of diagnostics explain the final scores. None of them trains anything.

- **Two pipeline steps**, `evaluate_stages` and `evaluate_latents`. They change no other file: they only read what
  the earlier steps wrote, and add one score file each, shown in the HTML report.
- **Tools run by hand** (`deepsynth/analysis/`), not pipeline steps. Each reads an experiment, or the input, and
  writes its own file in `diagnostics/` of the experiment (`text_answers` writes nothing; it prints). See
  [Tools run by hand](#tools-run-by-hand-deepsynthanalysis).

The two pipeline steps:

- **`evaluate_stages`: where is the quality lost?** `evaluate_fidelity` scores only the final synthetic table. If
  that score is bad, it cannot say which part of the model is responsible. This step gives the same scores to the
  table of every stage: each VAE alone, both VAEs without fusion, with fusion, and the final data.
- **`evaluate_latents`: are the latent spaces of the VAEs used?** For each VAE, which latent dimensions carry
  information about the patients, and which are "dead" (carry nothing, and only add noise for the diffusion).

## Files

```
deepsynth/evaluation/
├── stages.py    the step evaluate_stages   -> diffusion/stage_scores.json
└── latents.py   the step evaluate_latents  -> diffusion/latent_scores.json

deepsynth/analysis/                 tools run by hand, not pipeline steps
├── latent_pca.py               how many dimensions the latents really use  -> diagnostics/latent_pca.json, .png
├── bound_counts.py             values on scikit-learn's ±5.2 bounds         -> diagnostics/bound_counts.html, .json
├── decoder_mask_check.py       continuous decoder and the missing pattern   -> diagnostics/decoder_mask_check.log
├── column_structure.py         what each input column looks like            -> diagnostics/column_structure.log
├── score_formula.py            is a score an exact formula of its items     -> diagnostics/score_formula.log
├── text_answers.py             the text answers of the number columns       -> printed only (data owner only)
├── figure_cross_attention.py,
│   figure_distributions.py,
└── make_deepsynth_architecture.py   draw figures (architecture, distributions); no diagnostic
```

The two pipeline steps run in block 6 of `run_pipeline.py`, after `evaluate_fidelity` and before `write_report`:

```
evaluate_fidelity  ->  evaluate_stages  ->  evaluate_tails  ->  evaluate_latents  ->  evaluate_privacy  ->  write_report
```

`evaluate_tails` (extreme values of every stage, `deepsynth/evaluation/tails.py`) is described in
`docs/TAIL_METRICS.html`. It writes `diffusion/tail_scores.json` and `diffusion/tail_report.html` (the tail section
of the report, as a page of its own).

The report needs the score file of every evaluation step (`evaluate_fidelity`, `evaluate_stages`, `evaluate_tails`,
`evaluate_latents`, `evaluate_privacy`): it stops and names the missing file if one of them has not run.

Each of the two steps can run alone on an existing experiment folder, in the activated `.venv`:

```bash
python -m deepsynth.evaluation.stages  --config my_run.config.yaml --experiment experiments/<folder>
python -m deepsynth.evaluation.latents --config my_run.config.yaml --experiment experiments/<folder>
```

---

## Quality at each stage (`stages.py`, step `evaluate_stages`)

### What it scores

The pipeline decodes five tables. The first four rebuild the **real patients** from their own latents (the checks);
the last one holds the **new, synthetic patients**.

| Stage | Table | Written by |
|---|---|---|
| Categorical VAE | `vae_cat/reconstructed_cat.csv` | `check_categorical_vae` |
| Continuous VAE | `vae_continue/reconstructed_cont.csv` | `check_continuous_vae` |
| Both VAEs, no fusion | `joint_latents_nocross/reconstructed_nocross.csv` | `check_baseline` |
| With fusion | `joint_latents/reconstructed_joint.csv` | `check_fusion` |
| Final synthetic data | `diffusion/synthetic_data_full.csv` | `decode_synthetic` |

Each table is compared with the real data (`processed/dataset.csv`) with **the functions of `evaluate_fidelity`**
(`deepsynth/evaluation/fidelity.py`), unchanged:
- categorical JSD: Jensen-Shannon divergence of the category shares, mean over the categorical and ordinal columns;
- continuous Wasserstein: mean over the continuous columns;
- correlation Frobenius (normalised): distance between the association matrices of the real and the decoded data;
- MMD² (RBF kernel) and Fréchet distance: the global distance between the two datasets.

So the numbers of a stage can be compared with those of `fidelity_scores.json`. The last row (final synthetic data) is
exactly the score of `evaluate_fidelity`; a test checks it.

**A table of one VAE holds only that VAE's columns.** It gets the marginal score of its column type (JSD for the
categorical VAE, Wasserstein for the continuous VAE) and `n/a` for the scores that need every column (correlations,
MMD, Fréchet distance).

**What is refused:**
- a missing table: the step stops before computing anything, and names the file and the step that writes it;
- a table that holds only some columns of one type: its mean would be over other columns than the other rows, so the
  step stops and names the missing columns;
- a table that holds no column of the real data.

### Output: `diffusion/stage_scores.json`

```
real_rows        number of real patients
stages           one entry per stage, in the order above:
  stage, table                          the stage and its table (relative to the experiment folder)
  rows                                  number of rows of the table
  categorical_jsd, continuous_wasserstein,
  correlation_frobenius, correlation_frobenius_normalized,
  mmd2_rbf, frechet_distance, fid_n_components     the scores, unrounded (null: n/a)
```

The report shows them in the section **"Quality at each stage"**: one row per stage.

### How to read it

Example, the reference schizo run:

| Stage | Cat. JSD | Cont. Wasserstein | Corr. Frobenius | MMD² | Fréchet |
|---|---|---|---|---|---|
| Categorical VAE | 0.0093 | n/a | n/a | n/a | n/a |
| Continuous VAE | n/a | 0.1339 | n/a | n/a | n/a |
| Both VAEs, no fusion | 0.0120 | 0.1339 | 0.0891 | 0.00355 | 3.095 |
| With fusion | 0.0121 | 0.1341 | 0.0888 | 0.00350 | 3.078 |
| Final synthetic data | 0.0080 | 0.1943 | 0.1032 | 0.00416 | 4.772 |

Lower is better everywhere. A large gap between two rows points to the stage that loses quality. Here the fusion
changes almost nothing (no fusion vs with fusion), and the correlations and global scores get worse between the fusion
and the final data.

**Two limits to keep in mind:**
- **The tables are not all decoded the same way.** The four checks take the most probable category; the final table
  draws it with the `decoding` settings of the config; the check of the categorical VAE takes the most probable
  ordinal level where the other tables take the rounded expected level. So the categorical score of two rows decoded
  differently cannot be compared directly: that is why the final data has a lower JSD than the checks here. The two
  joint checks (no fusion, with fusion) use the same rule and can be compared. See `SCIENCE_NOTES.md` §25, and the
  setting `decoding.checks_draw` below. The continuous values are drawn the same way in all five tables (a mixture
  component by its weight, then a value inside it, no temperature), so they are not affected.
- **The continuous checks decode random draws**, not the encoder's means (`SCIENCE_NOTES.md` §26).

### The setting `decoding.checks_draw`

How the three check steps that decode categorical and ordinal columns (`check_categorical_vae`, `check_baseline`,
`check_fusion`) pick those values:

| `checks_draw` | Categories | Ordinal levels |
|---|---|---|
| `false` (the default; the reference results) | the most probable one | the most probable one (`check_categorical_vae`), the rounded expected level (joint checks) |
| `true` | as the final table: drawn with `decoding.sample_cats` and `decoding.cat_temp` | as the final table: drawn with `decoding.sample_ords` and `decoding.ord_temp` |

With `true`, the four checks and the final table pick their values with one rule, so their categorical rows can be
compared. Only the check tables and their stage scores change: nothing else reads them, so the synthetic data stays
the same. `check_continuous_vae` and `decode_synthetic` do not depend on it.

To try it on an existing run, without training anything, work on a copy of the experiment folder, then compare its
"Quality at each stage" table with the original:

```bash
source .venv/bin/activate
cp -r experiments/<folder> experiments/<folder>_draw
E=experiments/<folder>_draw
python -m deepsynth.vae_cat.reconstruct          --config my_run.config.yaml --experiment $E --set decoding.checks_draw=true
python -m deepsynth.fusion.decode check_baseline --config my_run.config.yaml --experiment $E --set decoding.checks_draw=true
python -m deepsynth.fusion.decode check_fusion   --config my_run.config.yaml --experiment $E --set decoding.checks_draw=true
python -m deepsynth.evaluation.stages            --config my_run.config.yaml --experiment $E
```

---

## Latent spaces of the VAEs (`latents.py`, step `evaluate_latents`)

### What it measures

For each patient and each latent dimension, the encoder of a VAE gives a **mean μ** (where the patient sits on that
dimension) and a **spread σ** (how unsure it is). A dimension is useful when its μ differs between patients and σ
is small. It is **dead** when the encoder puts every patient at μ ≈ 0 with σ ≈ 1: it says nothing about the patient,
the decoder ignores it, and the diffusion has to learn noise there.

The measure is the **KL of each dimension against N(0, 1)**, averaged over the patients:

```
KL = 1/2 (μ² + σ² − 1 − ln σ²)
```

the same formula as the VAE search (`deepsynth/vae_cat/search.py`, `deepsynth/vae_continue/search.py`). Examples:
- μ = 0 and σ = 1 for every patient: KL = 0, the dimension is exactly N(0, 1), dead;
- a patient at μ = −1.2 with σ = 0.2: KL = 1.85, the dimension tells this patient apart.

### How it is computed

For each VAE:
1. take the run every other step uses (`select_best_run` on its `run_metrics.csv`);
2. rebuild that run's model from its checkpoint (`vae_run<k>_vae.pth`), with the sizes read from the weights
   (`deepsynth/utils/vae_rebuild.py`), as the check steps do;
3. encode **all** the real patients again, in evaluation mode, with exactly the input the training uses (same columns,
   same order, same handling of missing values), and read μ and σ directly;
4. per dimension: the mean and spread of μ over the patients, the mean σ, and the KL.

**Why the patients are encoded again** instead of reading the saved latent files: the continuous VAE saves one random
draw `μ + σ × noise` per patient, not μ. On those draws a dead dimension still spreads like N(0, 1) and looks
healthy. Only μ and σ can show it. For the categorical VAE, which saves μ, the re-encoded μ is identical, bit for bit,
to its saved file (checked on the reference run, and by a test).

### The dead rule and its setting

A dimension is **dead if its KL is below the threshold**:
- `vae.categorical_score.dead_dim_threshold` for the categorical VAE;
- `vae.continuous_score.dead_dim_threshold` for the continuous VAE.

These are the keys the VAE search already grades the candidates with, so this step and the search apply the same rule
(`<`: a KL exactly at the threshold is active). The configs set **0.05**. With σ ≈ 1, that means μ stays within about
±0.3 of 0 for every patient; with μ ≈ 0, σ stays between about 0.78 and 1.23. Changing the key also changes how the
search grades its candidates.

### Output: `diffusion/latent_scores.json`

```
vaes             one entry per VAE (categorical, then continuous):
  vae, run, patients, dimensions        the VAE, the run checked, the number of patients and of latent dimensions
  dead_dim_threshold                    the threshold used
  active_dims, dead_dims                the counts
  training_dead_dims                    the count the training recorded for this run, on its validation part only
  mean_kl                               the mean KL over the dimensions
  rows                                  one per dimension: dim, mean_mu, spread_mu, mean_sigma, kl, dead
```

The report shows them in the section **"Latent spaces of the VAEs"**:
- a table per VAE: dimensions, active, dead, threshold, the training's count, mean and smallest KL;
- a chart per VAE: the KL of every dimension as bars, largest first, active in blue and dead in gray, with the
  threshold as a dashed line (log scale).

### How to read it

- Many dead dimensions: the latent space is larger than the data needs (`z_dim`), or the KL weight β pushes too hard
  and collapses dimensions.
- The count can differ slightly from `training_dead_dims`: the training counts on its validation part only, this step
  on all patients.

Example, the reference schizo run: 256 dimensions per VAE and none dead; the KL goes from 0.29 to 1.40 for the
categorical VAE and from 0.96 to 4.69 for the continuous VAE, far above 0.05.

**Limit, for the continuous VAE:** the checkpoint holds the model of the **best** epoch, while the latents used by the
fusion and the diffusion were made by the model of the **last** epoch, and are random draws. So the check describes
the encoder that goes with the decoder, not exactly the one that made those latents (`SCIENCE_NOTES.md` §14 and §26).

---

## Latent size by PCA (`deepsynth/analysis/latent_pca.py`, run by hand)

Not a pipeline step. It checks how many dimensions the latents really use (why it was added:
[EXTREMITIES_BRANCH_HISTORY.md](../EXTREMITIES_BRANCH_HISTORY.md)).

- Run: `.venv/bin/python -m deepsynth.analysis.latent_pca --config <config> --experiment experiments/<folder>`.
- Inputs: the joint latents, the categorical and continuous blocks, the continuous μ and log-variance
  (re-encoded), and the generated latents. A missing file stops the run and names the step that writes it.
- What it reports for each set:
  - the explained-variance curve;
  - the components needed for 80/90/95/99 % of the variance;
  - the effective dimension, compared with Gaussian noise of the same shape.
- It also reports:
  - the noise share of the continuous draws (how much of each dimension is σ·ε);
  - a Mahalanobis check of whether the generated latents reach the outer shell of the real ones. It is fitted on half
    the real patients and scored on the other half.
- Output: `diagnostics/latent_pca.json` and `diagnostics/latent_pca.png`. It writes aggregate numbers only, never a
  patient row.

## Values on scikit-learn's ±5.2 bounds (`deepsynth/analysis/bound_counts.py`, run by hand)

Not a pipeline step (it motivates the mid-rank normal score, `preprocessing.normal_score: mid_rank`).

- Run: `.venv/bin/python -m deepsynth.analysis.bound_counts --config <config> --experiment experiments/<folder>`.
- Why: scikit-learn's quantile transform can send a column's lowest or highest values to exactly ±5.199. On the
  float32 values of `build_dataset`, this happens to:
  - the lowest level of few-level columns (Likert items, sum scores);
  - constant and two-value columns;
  - the clipped minimum of some continuous columns (it depends on float rounding).
- Output, per continuous column:
  - the number of observed rows and of distinct values;
  - the share of rows at −5.2 and at +5.2 in the experiment's dataset;
  - the share at ±5.2 without the clip;
  - the largest score `normal_score: mid_rank` would give.
- Output: `diagnostics/bound_counts.html` (sentences, a bar chart of the affected columns, histograms of the
  6 worst columns today and with `mid_rank`, the table with a hint on each header) and
  `diagnostics/bound_counts.json`. Counts and shares only: no patient value.

## Continuous decoder and the missing-value pattern (`deepsynth/analysis/decoder_mask_check.py`, run by hand)

Not a pipeline step. Nothing is trained: it decodes the saved latents of the real patients with the trained continuous
VAE, and asks how much the decoder loses with the missing-value pattern it gets at generation.

- Run, from the folder the pipeline was started from (the training records the latents path relative to it):
  `.venv/bin/python -m deepsynth.analysis.decoder_mask_check --config <config> --experiment experiments/<folder>`.
- Ways of decoding, chosen from the checkpoint (`vae.continuous_training.missing_head_input`):
  - `latent`: `predicted pattern` (as `decode.py` and `reconstruct.py`: the missing cells chosen from the latent first,
    each column with its real share, then the values with that pattern) and `real pattern` (as in training);
  - `latent_and_pattern` (older models): `all present, predicted missing cells` (the old decoding),
    `all present, real missing cells` and `real pattern`.
- Scale: two random halves of the real patients against each other, and the final synthetic table if there is one.
- Summary scores, one line per way: Wasserstein distance (in normal scores and in original units), mean shift,
  correlation error, tail mass error, missing-pattern error.
- Per-column table, fewest observed patients first:
  - `observed`: the number of patients with a value;
  - `distance` and `shift` for each way but `all present, real missing cells`, and for the final table if there is
    one;
  - "own", the Spearman correlation with the patient's own value: `own, mean` (the mean of the mixture), `own, draw`
    (a drawn value, real pattern), and the value drawn as the pipeline draws it: `own, output` (`latent`) or
    `own, today` (`latent_and_pattern`).
  The correlation, tail and pattern errors are in the summary only, not per column.
- Pair table: up to 25 pairs with a real Spearman correlation of at least 0.3 in absolute value, with their correlation in the real data, in each way but `all present, predicted missing cells`,
  and in the final table if there is one; the largest loss in the last table first. A pair is two continuous columns,
  or a continuous and an ordinal column (the real ordinal values, except in the final table).
- Two verdicts after the summary:
  - **Missing pattern:** for distance and in values, the pipeline's way minus the real pattern is at most the gap between
    two halves of the real patients;
  - **Columns remembered:** every column's decoded mean has a correlation of at least 0.7 with the patient's own value
    (our own limit). The columns below it, or without a correlation, are named, the lowest first.
- Output: `diagnostics/decoder_mask_check.log`. Averages, counts and column names only: no patient row, no value.

## Tools run by hand (`deepsynth/analysis/`)

The sections above describe `latent_pca`, `bound_counts` and `decoder_mask_check`. The three tools below read the
input files as `build_dataset` reads them (same visit filter, join and missing codes). None of them is a pipeline
step, and none trains anything or changes a file of the experiment.

### Structure of the input columns (`deepsynth/analysis/column_structure.py`)

- Run: `.venv/bin/python -m deepsynth.analysis.column_structure --config <config> --experiment experiments/<folder>`.
- What: does each typed column look like its declared type? Per column: the type, whether the experiment trained on
  it, observed patients and missing share, distinct values, whether the values are whole numbers, decimals or text,
  the share at the most frequent, lowest and highest value, and a `check` column that says why the type may not fit
  (for example an isolated lowest or highest value, often a code read as a number).
- A second table lists the `continue` and `ord` columns that mix numbers and text: how many cells are text, and their
  shapes (every number written `N`, every word written `word`: `>300` is `>N`). The last lines name the input columns
  that are not read (no type, or `ignore`).
- Output: `diagnostics/column_structure.log`. Column names and counts only: no cell value, no patient id. The checks
  are suggestions: only somebody who knows a column can say whether its levels have an order.

### Is a score a formula of its items? (`deepsynth/analysis/score_formula.py`)

- Run: `.venv/bin/python -m deepsynth.analysis.score_formula --config <config> --experiment experiments/<folder>
  --formula SCORE=ITEM,ITEM,...` (`--formula` is repeatable, one per score).
- What: before a score is computed from its items (`decoding.derived_columns`), its formula must be known exactly.
  Per score: the patients with the score and every item, with the score but an item missing, and with every item but
  no score; the weight of each item (least squares, one constant per score); and the share of patients whose stored
  score equals, exactly, the plain sum of the items, and the formula with the weights rounded to whole numbers. 100 %
  means the score can be computed.
- The columns do not need a type: a column the types file does not list, or ignores, is read as numbers for this
  check only.
- Output: `diagnostics/score_formula.log`. Counts, shares and weights only: no patient value, no patient id.

### Text answers of the number columns (`deepsynth/analysis/text_answers.py`)

**This tool prints cell values.** It is run by the person allowed to see the data, in their own terminal. Coding
agents never run it (`rules.md`, Rule 1).

- Run: `.venv/bin/python -m deepsynth.analysis.text_answers --config <config>` (add `--columns a b` for some columns
  only, of any type).
- What: for every `continue` and `ord` column that holds text, its distinct texts, the most frequent first, with the
  number of patients. The cells are first read as `build_dataset` reads them, so a text already in
  `input.text_to_number` (and, with `input.decimal_comma: true`, a number with a decimal comma) is counted with the
  numbers: what is listed is what is left to clean. See [PREPROCESSING.md](PREPROCESSING.md), "Text in number
  columns".
- Output: printed only; no file, no log.

### Figures

`figure_cross_attention.py`, `figure_distributions.py` and `make_deepsynth_architecture.py` draw figures (the
architecture, the fusion, distribution plots). They are not diagnostics.

## Tests

- `tests/test_evaluation_steps.py`:
  - the stage scores equal the fidelity functions' numbers, and the final row equals `evaluate_fidelity`;
  - VAE tables get only their own score;
  - missing or partial tables are refused;
  - the report shows the saved scores of both sections, and stops without them.
- `tests/test_latents.py`:
  - the KL formula on known values, and the dead rule at the threshold;
  - the step on two tiny VAEs trained for the test: re-encoded μ equal to the training's saved latents, the threshold
    read from the config, a missing training named with its step, the report section.
- `tests/test_check_picking.py`: `decoding.checks_draw`, how the check steps pick the categorical and ordinal values.
- `tests/test_tails.py` and `tests/test_tail_recall.py`: the tail metrics, the step `evaluate_tails` and its page,
  tail recall and the tail mass error.
- One file per tool run by hand, on fake data only: `tests/test_latent_pca.py`, `tests/test_decoder_mask_check.py`,
  `tests/test_column_structure.py`, `tests/test_score_formula.py`, `tests/test_text_answers.py`.
- `bound_counts` has no test file of its own: it is tested in `tests/test_normal_score.py`.
