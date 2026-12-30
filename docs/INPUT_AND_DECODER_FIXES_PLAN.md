# Plan: input reading, column types and decoder fixes

Written on 2026-12-28. Owner: Engin. For a coding agent working in this repository.
Comes after `PREPROCESSING_FIXES_PLAN.md` and `TAIL_GUIDING_OBJECTIVES_PLAN.md`, which are done.

**Goal.** Extreme answers must reach the model, every column must be remembered by the model, and the decoder must be
used the way it was trained. Then **one** training, compared with the best run so far.

**Base.** The tail-weighting config, with the quantile-matching loss off.

**Scope: DeepSynth does not clean data.** It reads data that has already been through quality control. When the input
breaks a rule (a text in a number column, for example), DeepSynth stops and says where, without printing any value,
and the data owner fixes the data upstream. A setting that changes the values of the input is a temporary exception,
marked as such: `text_to_number` and `decimal_comma` (step 2).

**Scope: DeepSynth is generic.** Some settings of this plan answer the needs of the data of the current comparison
(questionnaires whose totals are sums of items) more than the needs of any dataset. They are temporary too:
`derived_columns` (step 3). Whether they stay will be decided later; until then their code, config comments and docs
say that they are temporary.

## Rules for the coding agent

1. Read `rules.md` and `CLAUDE.md`. Never open a data file or a log in `experiments/` without Engin's yes. Explain each
   step and wait for Engin's approval before coding.
2. One pull request per step, in the order below. Tests use made-up data only.
3. No column name, value or threshold of a real dataset in code, tests or docs. They belong in the user's config.
4. A new setting goes in `run.config.example.yaml`, `tests/fixtures/pipeline.config.yaml`, every config of the
   repository, and `deepsynth/config.py`. Its default keeps today's behaviour.
5. Names in code and configs are scientific names. Never "step 4" or "fix 2".
6. Four diagnostics written with this plan are in the working tree, not committed yet: `column_structure`, `decoder_mask_check`,
   `score_formula` and `text_answers` in `deepsynth/analysis/`, and their tests. Commit them first, unchanged, in their own
   pull request.

## Overview

| Step | What is wrong | Fix | Training needed |
|---|---|---|---|
| 1 | A missing code applies to a whole type | Codes per column | yes |
| 2 | Text answers are lost, or sorted in the wrong order | The user gives the number of each text answer (temporary) | yes |
| 3 | A score is generated although it is a formula of its items | Compute it after the generation (temporary) | yes |
| 4 | The continuous decoder is used differently from its training | Draw the missing cells first, then the values | yes |
| 5 | The continuous VAE copies a few columns and neglects the others | Minimum width, equal weight per column, more epochs | yes |
| 6 | The fusion cannot see the level of an ordinal column | The right expected level | yes |
| 7 | Unlikely categories are drawn too often | Temperature 1.0 | no (config only) |

---

## Step 1. Missing codes per column

**Where:** `deepsynth/preprocessing/missing_values.py` (`codes_for`, new `missing_values_from_config`),
`deepsynth/config.py` (`_validate_missing_values`), `build_dataset.py` (`read_input` and the functions listed below),
`column_rules.py`, `infer_data_types.py`, and the diagnostics `column_structure`, `text_answers` and `score_formula`.

**Problem.** `input.missing_values` gives codes per type. In one column 0 can mean "not assessed", and in another
column of the same type 0 is a normal answer. A code such as 9999 ("does not know") in one column is read as a real
value, becomes the most extreme one, and is generated in the synthetic data.

**Fix.** A new part, `columns`. Its codes are **added** to the codes of the type:

```yaml
missing_values:
  cat: -1
  ord: -1
  continue: []
  heure: []
  columns:
    <column a>: 9999
    <column b>: [0, 9]
```

`codes_for(missing_values, column_type, column)` returns the codes of the type, then the codes of the column, without
duplicates. `column` is required, so no caller can forget it. A mapping without `columns` reads as `columns: {}`.

**What the code needs for this.** Found while reading the code, not visible in the config:

1. **Reading the config.** `as_dict` reads one level only: `columns` would arrive as a `SimpleNamespace`, not a dict,
   and the codes of a column would never be found. A new function, `missing_values_from_config(block)` in
   `missing_values.py`, reads both levels and returns a plain dict. The six places that call
   `as_dict(cfg.input.missing_values)` use it.
2. **Functions that take the codes of a whole type.** `filter_dominant`, `encode_categorical`, `encode_ordinal` and
   `continuous_to_numeric` receive one set of codes for all the columns of a type, so they cannot treat two columns of
   the same type differently. They receive `missing_values` instead and look up the codes of each column. Six test
   calls pass a set of codes today (4 in `test_missing_values.py`, 2 in `test_continuous_dominance.py`): only the way
   they pass the codes changes, not what they check.
3. **The other callers pass the column:** `drop_missing_columns`, `judge_column`, `add_observed_helpers`, the time
   columns (`heure`) in `build_dataset`, `column_structure`, `text_answers` and `score_formula`. In `score_formula`, an
   untyped column keeps the codes of every type, as today.
4. **`infer_data_types` has no config:** it runs before the config is written, and its codes (`--missing-code`) apply
   to every column. New option, repeatable: `--column-missing-code COLUMN=CODE`. The code is missing in that column only,
   so a code such as 9999 no longer counts as a level when the type of that column is guessed. `--missing-code` does
   not change.
5. **A listed column that does not exist.** The config is checked before any input file is read, so the column names
   are not known yet. The check is in `read_input`, against the typed columns of the input (names in lower case, as they
   are read), **before** the columns with too many missing cells are dropped: a dropped column exists. `build_dataset`,
   `load_raw_continuous` and the diagnostics all read through `read_input`, so they all check. The message gives the
   names written in the config only, never a value of the data.
6. **Validation in `config.py`.** `columns` maps a column name to one code or a list of codes. Names are in lower case
   (the input names are read in lower case). The codes follow the rules of the codes of a type.

**Configs.** `config.py` has no defaults: every key must be written in the config. `columns` is therefore required. It
is added to `run.config.example.yaml` and `tests/fixtures/pipeline.config.yaml` only (the tests load the second). **No
other config is changed**, the configs under `configs/` included. A config without `columns` stops with a message
that says exactly what to do:

```
input.missing_values.columns: missing.
  This setting gives missing codes to single columns, added to the codes of their type.
  To keep this config working exactly as before, add this line under input.missing_values:
      columns: {}
  To give codes to single columns:
      columns: {<column>: 9999, <other column>: [0, 9]}
```

**Value that keeps today's behaviour:** `columns: {}`.

**Tests.** The same value is missing in the listed column and kept in another column of the same type; the codes of the
type still apply to the listed column; a listed column that does not exist is refused, and a listed column that is
dropped for missingness is accepted; a config without `columns` stops with the message above; a name not in lower case and an
invalid code are refused; `columns: {}` gives an identical dataset (`dataset.csv` and `metadata.json`);
`--column-missing-code` changes the guess of its column only.

## Step 2. Text answers that mean a number

> **Temporary, for this comparison only.** The run of this plan reads the same uncleaned input as the earlier runs, so
> that its results can be compared with theirs. Cleaning the data (text answers, decimal commas) is the job of the
> quality control of the data, **before** DeepSynth, not DeepSynth's. Once the comparison is done, the input will be
> the cleaned data, and `text_to_number` and `decimal_comma` will be removed.
>
> What DeepSynth keeps for good is generic and only **alerts**: `unread_text: stop` stops and names the columns that
> still hold text, with their number of cells, and never changes a value.
>
> Until they are removed, the code, the config comments and the docs of `text_to_number` and `decimal_comma` say that
> they are temporary and that the data should be cleaned upstream.

**Where:** new module `deepsynth/preprocessing/text_to_number.py` (one shared reader), called by `build_dataset`,
`load_raw_continuous`, `score_formula` and `text_answers`; `read_input` checks the map; `decode_dataset.py`;
`config.py`.

**Problem.** Three cases, all silent today:

| Cell | Type | Today | Damage |
|---|---|---|---|
| `>60` | continue | read as missing | the most extreme patients are deleted |
| `0 = never`, `1`, ..., `10` | ord | all levels sorted as text: 0, 1, 10, 2 | wrong order |
| `unknown` | ord | becomes the highest level | false extremes |

**Fix 1: `input.text_to_number`.** The user writes what each text answer is worth:

```yaml
text_to_number:
  <column a>: {">60": 61}
  <column b>: {"0 = never": 0, "10 = always": 10}
  <column c>: {"last week": 1, "last year": 2, "more than a year ago": 3}
```

- It is applied before the missing codes and the type conversion, for `continue` and `ord` columns. Texts are compared
  without the spaces around them.
- Column c shows that this also gives the order of a purely textual ordinal column. No other setting is needed for that.
- A text that means "unknown" goes in the missing codes of the column (step 1), not here.
- The map is saved in `metadata.json`. `decode_dataset` writes the text back, unless the real data also held that number
  written as a number: then the number is written.
- Several spellings of one answer can have the same number (`"71-80"` and `"71 - 80"`): the first one listed that the
  data holds is written back. (At first two texts with one number were refused; real data had such spellings.)

**Fix 2: `input.decimal_comma`** (`false` by default). `true`: in `continue` and `ord` columns, a cell with digits, one
comma and digits is a decimal number (`0,85` is 0.85). A cell with a comma **and** a point is never converted.

**Fix 3: `input.unread_text`**, what to do with a text cell that is still not a number in a `continue` or an `ord`
column. An `ord` column written in words only, without a full map, counts too: its levels would be sorted as text.
- `legacy` (default): the data as today; the columns and their counts are printed as a warning;
- `stop`: `build_dataset` stops and names the columns with the number of such cells. **It never prints the texts.**

New runs use `stop`, so that nothing can be lost silently again.

**Helper for Engin only.** `python -m deepsynth.analysis.text_answers --config <config>` already exists. It prints the
distinct texts of these columns with their counts in the terminal, and writes no file. It reads the cells as
`build_dataset` does, so it lists only the texts not yet in `text_to_number`. **Agents never run it.**

**Also refused:** a text that is already a number, a column that is not a typed `continue` or `ord` column, and a text
or a number that is a missing code of the column. Each setting is required in the config; a config without it stops
with a message that gives the line to add (`text_to_number: {}`, `decimal_comma: false`, `unread_text: legacy`).

**Tests.** `>60` is kept, trained as the highest value and written back as `>60`; the order of column c; `0,85` with both
settings; `stop` names the column and the count but not the text; `legacy` gives an identical dataset.

## Step 3. Scores computed after the generation

> **Temporary.** Totals that are sums of items are typical of the questionnaires of the data of the current
> comparison. DeepSynth is meant to be generic, so `derived_columns` is kept only for now: whether it stays will be
> decided later. Until then, its code, config comments and docs say that it is temporary.

**Where:** new module `deepsynth/preprocessing/derived_columns.py`, `build_dataset.py`, `decode_dataset.py`,
`fusion/decode.py` (`decode_synthetic`), `report/generate.py`, `config.py`.

**Problem.** A total score generated next to its items does not match them.

**Fix.** The total is not generated: it is an end step, computed from the decoded items, only for the result. The
user gives the formula, in `decoding.derived_columns`:

```yaml
decoding:
  derived_columns:
    <total>:
      constant: 0
      items:
        <item 1>: 1                                           # a number item: its weight
        <item 2>: {weight: 1, values: {"yes": 1, "no": 0}}    # a text item: its weight and what each answer is worth
```

- **Training.** The total keeps its type in the types file, but it is taken out of the training. The items are trained
  as usual (a text item stays a text column for the model: its `values` are used only to compute the total).
- **Check at the start of `build_dataset`**, on the values as read (before any clipping). It stops, naming the total or
  the item and never a value of the data, if:
  - the total or an item is not a typed column of the input;
  - an item is dropped before training (too many missing cells, one dominant value, column rules): the synthetic data
    would have no value for it;
  - a cell of an item is a text without a number in its `values`, or a cell of the total is not a number;
  - no real patient has the total and all its items, or one of them does not match the formula (tolerance 0.000001):
    then it gives the share of the patients that match. `score_formula` finds the weights beforehand.
- **Refused in the config:** a total among its own items, a total used as an item of another total, a total that is a
  conditioning column.
- **At the end.** The total is computed from the decoded items and written in `synthetic_data_decoded.csv` only. If an
  item is missing, the total is missing.
- **Reports.** Every existing score and section is unchanged: the total is in none of them. A separate section of the
  report, "Totals computed after generation", compares the real and the synthetic totals with its own metrics, which
  enter no other score. It reads two files, each total and its items as numbers in original units:
  `processed/derived_totals_real.csv`, written by `build_dataset`, and `diffusion/derived_totals_synthetic.csv`,
  written by `decode_synthetic`. Per total:
  - the distributions, real against synthetic (plot, mean, standard deviation, quantiles, missing share);
  - the extremes: the share of synthetic patients beyond the real 1st, 5th, 95th and 99th percentiles;
  - the correlation of the total with each of its items, real against synthetic. An extreme total needs several high
    items in the same patient, so this shows whether the correlations between the items were kept.
- An item written back by the column rules (one single value) is in the output, so it is accepted.
- Without `derived_columns`, no file is added and the report has no such section.

**Value that keeps today's behaviour:** `derived_columns: {}` (required in the config, like every key; a config without it
stops with a message that gives the line to add).

**Tests.** Every synthetic total equals its formula; a text item is converted by its `values`; a missing item gives a
missing total; a wrong formula stops with a share and no value; each refusal above; the total is not trained;
`derived_columns: {}` gives identical outputs; the report section exists only with `derived_columns`.

## Step 4. The missing cells first, then the values

**Where:** `TabVAE` (`vae_continue/model.py`), `vae_continue/decode.py`, `vae_continue/reconstruct.py`,
`decode_cont_features` (`fusion/cross_attention.py`).

**Problem.** During training the decoder receives the latent **and the real pattern of missing cells** of the patient. When
it is used, it receives something else: "nothing is missing" in `decode.py` and `reconstruct.py`, "everything is missing" in the
fusion. It has never seen these patterns with these latents, so the values it gives are shifted. With the real
latents of the real patients, giving back the right pattern removed about half of the error of the distributions.

A second problem: the part that predicts the missing cells also receives the pattern as input, so it learns to copy it.

**Fix.** New setting `vae.continuous_training.missing_head_input`:
- `latent_and_pattern` (default): today;
- `latent`: the head that predicts the missing cells reads the latent only.

With `latent`, one shared function decodes in this order, and `decode.py` and `reconstruct.py` both call it:
1. predict the probability of each cell being observed, from the latent;
2. choose the observed cells: in each column, the round(real share x patients) most probable ones. Today's
   calibration (a quantile threshold with ">") leaves one cell missing in a column that has none in the real data;
   this choice does not. The old path is not changed, so `latent_and_pattern` stays byte for byte as before;
3. run the decoder with the latent and **this** pattern;
4. draw the values; the cells not chosen are missing.

In the fusion, the patients are real, so `decode_cont_features` receives their real pattern, for the target and for
each batch (same rows as the latents).

The setting is saved with the checkpoint. A checkpoint without it is read as `latent_and_pattern`.

**Tests.** With `latent`, changing the pattern does not change the predicted probabilities; the decoder receives exactly the
pattern of the output table; an old checkpoint loads and decodes as before; the fusion refuses a pattern whose rows do
not match the latents.

## Step 5. A continuous VAE that remembers every column

**Where:** `decode_from_latent` and `vae_loss` (`vae_continue/model.py`), `vae_continue/search.py`, `vae_continue/train.py`.

**Problem.** Three things push the model to copy a few columns and neglect the others. Which columns are neglected
changes with the random seed.
1. **No minimum width.** The decoder gives each column a mixture of bell curves. The loss rewards narrower and narrower
   curves, so the model gains more by copying a few columns almost perfectly than by learning the others. That models with
   free widths have an unbounded likelihood is known (Mattei & Frellsen 2018, arXiv:1802.04826). That it causes *this*
   neglect is our explanation, supported by the test below.
2. **Every cell has the same weight.** A column with 10 % of its cells observed counts ten times less than a full column.
3. **The training stops too early.** With 60 epochs, the validation loss is often still going down at the end.

**Fix.** Two new settings in `vae.continuous_training`:
- `min_component_std`, in units of the normal scores. In `decode_from_latent`: `std = exp(log_std) + min_component_std`.
  The same function serves training, checks and generation, so all use the same width. `0` (default) = today.
- `reconstruction_average`: `cells` (default) = today, the average over all observed cells; `columns` = the average of each
  column over its observed cells, then the average over the columns that have an observed cell in the batch. It applies to
  the likelihood term, in training, in validation and in the score of the search. The other terms do not change.

The minimum is saved with the checkpoint when it is above 0 (`saved_min_component_std`) and read back when the model
is rebuilt, so every later step decodes with the width the model was trained with. The average only acts in training;
it is recorded in the experiment's copy of the config. The number of epochs is already a setting. At `0` and `cells`
every output of a run is byte-identical to before (checked on the fake pipeline: 126 of 133 files identical, the
others are the config copy, the logs and the two new columns of `run_metrics.csv`).

**Test on made-up data:** about 2,300 patients, 19 columns, 0 to 94 % missing, the network of the base config and
close to its training settings (patience 8 with 60 epochs, 20 with 150). The results are for **new** patients, not used for the training:
- *match*: correlation between a patient's real value and the value drawn from the same patient's latent, average of the
  columns;
- *neglected*: columns whose decoded mean has a correlation below 0.7 with the real value;
- *correlation error*: average error on the pairs with a real correlation above 0.3 and at least 100 patients;
- *distance*: average difference between the sorted real and drawn values, in normal scores.

| Minimum width | Average | Epochs | Seed | Match | Neglected | Correlation error | Distance |
|---|---|---|---|---|---|---|---|
| 0 (today) | cells | 60 | 1 | 0.51 | 11 of 19 | 0.062 | 0.067 |
| 0 (today) | cells | 60 | 2 | 0.57 | 9 | 0.091 | 0.066 |
| 0 | cells | 150 | 2 | 0.63 | 8 | 0.033 | 0.063 |
| 0 | columns | 150 | 1 | 0.76 | 5 | 0.055 | 0.071 |
| 0.2 | cells | 60 | 1 | 0.67 | 7 | 0.032 | 0.085 |
| 0.2 | cells | 150 | 1 | 0.83 | 4 | 0.043 | 0.068 |
| 0.2 | cells | 150 | 2 | 0.81 | 4 | 0.040 | 0.073 |
| 0.2 | columns | 60 | 1 | 0.84 | 1 | 0.060 | 0.068 |
| **0.2** | **columns** | **150** | **1** | **0.95** | **0** | **0.023** | **0.052** |
| **0.2** | **columns** | **150** | **2** | **0.96** | **0** | **0.028** | **0.050** |

These are one or two trainings per line. Real data may need another width: a width that is too large blurs the values
(with `cells` and 60 epochs, 0.3 gave a distance of 0.102 against 0.067 today). No single change was enough: the three
together were.

**Settings of the new run:** `min_component_std: 0.2`, `reconstruction_average: columns`, `patience: 20`, and
`continuous_search.epochs: [150]`. The fallback epochs and patience follow, so that the search compares models trained
long enough.

**Measure it in every run.** Add to `check_continuous_vae`: per column, the Spearman correlation between the real value and
(a) the mean, (b) one draw, decoded from the same patient's latent. `own_correlation` in
`analysis/decoder_mask_check.py` already computes it. Print names and correlations only, and add the lowest one to the
metrics of the training runs. It does not change the selection yet. Done in `vae_continue/own_correlation.py`
(`own_correlation` moved there): `check_continuous_vae` prints one line per column, `run_metrics.csv` gets
`own_correlation_lowest_mean` and `own_correlation_lowest_draw`.

**Tests** (`tests/test_component_width_and_column_average.py`). The defaults give identical outputs; every width is at
least the minimum; with `columns`, repeating the observed cells of one column does not change its weight; a column with no
observed cell in a batch does not give NaN; the minimum is read back from the checkpoint; the search score uses the
average of the training; the measure leaves the global random state unchanged; a config without the keys gives the
lines to add.

## Step 6. The expected level of an ordinal column

**Where:** `decode_cat_features` (`fusion/cross_attention.py`), `_logits_to_expected` (`vae_cat/model.py`).

**Problem.** The ordinal head is trained and sampled as probabilities over the levels (softmax). The correlation losses
compute its level as a sum of sigmoids, which belongs to another kind of ordinal model. Example with 4 levels and a
model that is 99.9 % sure:

| Level the model is sure of | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| Sum of sigmoids (today) | 1.64 | 1.64 | 1.64 | 1.64 |
| Right value | 0 | 1 | 2 | 3 |

The fusion therefore cannot see whether an ordinal column is high or low, and cannot keep its correlations. This must be
fixed **before** more columns become ordinal.

**Fix.** Expected level = Σ level × probability, over the real levels only (without the extra "missing" class, renormalised). One
shared function for both places. New setting `ordinal_expected_level: sigmoid_sum` (default) or `softmax`.

The setting is `vae.categorical_training.ordinal_expected_level`, read by the categorical VAE and by the fusion; the
shared function is `deepsynth/utils/ordinal_level.py`.

**Tests** (`tests/test_ordinal_expected_level.py`). The table above; the "missing" class does not change the result; the
gradient is not zero; `sigmoid_sum` gives exactly the old numbers; the training and the fusion loss use the setting; a
config without the key gives the line to add.

## Step 7. Temperature

In the new config: `decoding.cat_temp: 1.0`, `decoding.ord_temp: 1.0`. At 1.5 the drawn categories are flatter than the learned
probabilities, so rare levels appear too often. No code change.

---

## Column types (Engin, in the types file)

The reviewed types file is in the config folder of the new run, under `configs/input_and_decoder/`, with the settings of
steps 1 to 3. Use it only **after** step 6. The types file of the earlier runs does not change. Rules used:
- ordered answers with few levels: `ord`; yes / no / unknown: `cat`;
- a total whose items are all in the data: not trained, `derived_columns`;
- a text ordinal: `ord` with its order in `text_to_number`.

## The run

One config, in the folder under `configs/input_and_decoder/` that already holds its types file and its README. It starts from the tail-weighting config and changes
only what is listed in steps 1 to 7 and the types.

**Check before the diffusion** (real latents, no generation). Do not start the diffusion if one of these fails:
1. `build_dataset` ends with `unread_text: stop`;
2. the decoded mean of every continuous column has a correlation of at least 0.7 with the patient's own value (our own
   limit, not a published one);
3. the distributions decoded with the predicted pattern are as close to the real ones as with the real pattern, within
   the difference between two halves of the real patients. `decoder_mask_check` must be adapted to step 4.

**Then compare with the tail-weighting run**, variable by variable, since the types changed: distributions, correlations,
tail ratios at 5 % and 1 %, share at the lowest and highest level, the derived total, privacy. The averages of the two runs
are **not** comparable when a column changes type.

**Limit.** This run changes several things at once. The checks above show whether each repair works, but not how much each one
adds to the final score. A shorter table of single changes can follow if a result is surprising.

## Next training, not in this plan

- **The cleaned input.** The same run on the data after quality control, without `text_to_number` and `decimal_comma`.
  Then these two settings are removed from DeepSynth (step 2); `unread_text: stop` stays.

- **Replace the scores by their items**, where the items exist in the input files. It adds many columns, so it needs its own
  comparison. `score_formula` checks each formula first.
- **The target of the fusion.** It is computed from decoded values, not from the real data. A correlation lost by a VAE is
  therefore also absent from the target. If correlations between the two VAEs are still weak after step 5, compute the target
  from the real table.
