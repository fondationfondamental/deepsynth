# Preprocessing: `deepsynth/preprocessing/`

The first step of the pipeline, `build_dataset`. It turns the raw CSV files into the encoded dataset the two VAEs
are trained on, and keeps what is needed to turn encoded data back into the original units and labels.

## Files

```
deepsynth/preprocessing/
├── build_dataset.py     the step build_dataset: raw CSV files -> processed/ of the experiment
├── check_input.py       the checks of the input files against the config (dry run, and start of every run)
├── missing_values.py    the one place that decides which cells are missing (input.missing_values)
├── text_to_number.py    text cells in the number columns: input.text_to_number, decimal_comma, unread_text
├── derived_columns.py   totals taken out of the training and computed after decoding (decoding.derived_columns)
├── column_rules.py      which columns are trained, and what is written back (preprocessing.column_rules)
├── normal_score.py      the map from original units to normal scores and back (preprocessing.normal_score)
├── decode_dataset.py    encoded table -> original units and labels (used by the step decode_synthetic)
├── infer_data_types.py  a separate tool, not a pipeline step: guesses the type of every column of the input CSV
│                        files and writes them in a types file (YAML); see START_HERE.md, "Input data"
├── data_types_file.py   reading and checking of that types file (used by the tool, the checks and build_dataset)
├── type_row_to_yaml.py  a separate tool: moves the type row of CSV files into the types file (the type of row 2
│                        wins) and writes <name>_duplicate.csv without it, to reproduce past results
└── add_type_row.py      a separate tool, not used by the pipeline: copies the type row of a processed
                         dataset onto another CSV with the same column names
```

## Input

One CSV with one row per patient (`input.mode: single`), or a folder of CSV files with one visit kept per patient
(`input.mode: tables`). In every file: row 1 = column names, then the data. The types (`cat`, `ord`, `continue`,
`heure`) come from the types file `input.types_file` (written by `infer_data_types` and checked by you), or, if it
is `null`, from row 2 of each file. A column set to `ignore` or not listed in the types file is treated exactly
like an empty cell of row 2, so both ways give the same processed dataset. For files that already have a type row,
`type_row_to_yaml` moves it into the types file (the type of row 2 wins over the detected one) and writes copies of
the files without it, so that past results are reproduced exactly. The format, the two tools and how to check a
reproduction, with examples: [START_HERE.md, Input data](../../START_HERE.md#input-data).

## What `build_dataset` does, in order

1. **Read** the CSV, or every table of the folder, keeping the patient id and the typed columns. With
   `column_rules: drop_dominant`, columns with more than `preprocessing.max_missing` missing values are dropped
   here (in tables mode, table by table). Missing is decided by `input.missing_values` (see
   [Missing values](#missing-values-inputmissing_values-deepsynthpreprocessingmissing_valuespy)). With `keep_dominant` every column is judged later, once,
   on the final table (see [Which columns are trained](#which-columns-are-trained-preprocessingcolumn_rules-deepsynthpreprocessingcolumn_rulespy)).
2. **Tables mode:** keep the selected visit of each patient (`input.visit`), then join the tables on the patient id
   (a patient missing from one table is dropped). In both modes the rows are then sorted by patient id.
3. **Text answers** in `continue` and `ord` columns: `input.text_to_number` and `input.decimal_comma` turn them into
   numbers, then `input.unread_text` warns about the text left, or stops the run (see [Text in number
   columns](#text-in-number-columns-inputtext_to_number-inputdecimal_comma-inputunread_text-deepsynthpreprocessingtext_to_numberpy)).
4. **Totals** of `decoding.derived_columns`: checked on the real data, then taken out of the table; they are not
   trained (see [Totals computed after the generation](#totals-computed-after-the-generation-decodingderived_columns-deepsynthpreprocessingderived_columnspy)).
   Without the setting, nothing happens here.
5. **Continuous columns** (`continue`): the missing codes become missing, then a leading `<` is removed (`<5` -> 5).
   With `keep_dominant`, the column rules are applied here, on the final table. With `drop_dominant` and
   `preprocessing.continuous_dominance: drop`, a column where one value is more than `preprocessing.max_dominance`
   of its observed values (missing values left out) is dropped: it carries little more than its missing pattern
   (e.g. a score that happens to be the same for every observed patient of a dataset). With `keep` (the behaviour
   before this setting existed) it stays. Either way such columns are printed, with their share, never the value.
   No column is named in the code: the rule is decided on the data of each run. A trained continuous column with
   at most 10 distinct observed values is reported (see [Continuous columns with few distinct
   values](#continuous-columns-with-few-distinct-values)). Then the values are clipped to the
   percentiles `preprocessing.clip_percentiles`, then turned into **normal scores** (see the next section).
   Missing values stay missing.
6. **Time columns** (`heure`): each becomes two columns, `<name>_sin` and `<name>_cos`, turned into normal scores
   like the continuous columns.
7. **Categorical and ordinal columns** (`cat`, `ord`): with `drop_dominant`, a column where one value is more than
   `preprocessing.max_dominance` of its non-missing values is dropped (with `keep_dominant`, none). The columns
   are encoded as integer codes (0, 1, 2, ...). Missing = `-1`.

## Which columns are trained: `preprocessing.column_rules` (`deepsynth/preprocessing/column_rules.py`)

| Setting | What happens |
|---|---|
| `drop_dominant` | The rules of every run made before this setting: `max_missing` checked table by table when reading; cat/ord columns where one value is above `max_dominance` dropped (continuous ones too with `continuous_dominance: drop`). A dropped column is absent from the output. A constant continuous column is trained with `continuous_dominance: keep` (the default), and dropped with `drop`. |
| `keep_dominant` | Each column is judged **once, on the final table** (after the visit filter, the join and the conversion to numbers), with the three rules below. `max_dominance` and `continuous_dominance` are not used. |

With `keep_dominant`, in this order:

| The column has | Trained | In the output |
|---|---|---|
| too few observed patients: a missing share above `max_missing`, or fewer than `min_observed` | no | absent, listed in the report |
| one single observed value | no | **written back** with that value |
| anything else, even 99 % one value | yes | generated |

```yaml
preprocessing:
  column_rules: keep_dominant
  min_observed: 30      # a number of patients, or null for no minimum
```

- **Why a minimum count:** a share does not tell sizes apart. 5 % observed is 5,000 patients out of 100,000, but
  25 out of 500. There is no standard number: it is a judgement on your data.
- **Written back, no missing cell:** every synthetic patient gets the value.
- **Written back, with missing cells:** a yes/no column `<name>__observed` is trained with the categorical columns.
  The output has the value where it says yes, and is empty where it says no. This helper is never in the output and
  never scored. Input column names ending with `__observed` are refused.
- **Scores:** the main scores use only the trained columns: a written-back column would always be perfect.
- **A conditioning column** that is not trained (too few observed, or one value) stops `build_dataset` with a clear
  error.
- **A time column** (`heure`) is judged before it is split into its two parts.
- **Log and report:** one line per column not trained: its name, its rule and its number of observed patients, never
  a value. The report has a table "Columns not learned by the model". `processed/metadata.json` keeps the list
  (`not_learned`) and what to write back (`written_back`).
- **Same columns everywhere:** `evaluate_tails` reads the raw continuous values through the same rules.

`drop_dominant` gives the same processed dataset, byte for byte, as before this setting existed.

## Continuous columns with few distinct values

A column typed `continue` that takes only a few values, for example an item scored 0 to 4, is modelled as a smooth
curve: the synthetic data can hold values between the real levels. Typed `ord`, it would get one probability per
level.

`build_dataset` reports every trained continuous column with 2 to 10 distinct observed values (missing cells are
not a value; 10 is the limit `infer_data_types` uses between `ord` and `continue`):

```
Continuous columns with at most 10 distinct values (modelled as a smooth curve; consider ord in the types file):
  <column>: 5 distinct values
```

Names and counts only, never a value. **Nothing is changed:** the data and the results are the same as without the
check. You decide each column, and change its type in a copy of the types file. `processed/metadata.json` keeps the
list (`few_level_continuous`, an empty list if none), and the report shows it in a table "Continuous columns with few
distinct values" (no section for an experiment made before this check existed).

## Missing values: `input.missing_values` (`deepsynth/preprocessing/missing_values.py`)

Whoever built the input files chose how to write "not collected": an empty cell, or a code such as `-1`, `-9`,
`9999` or `NR`. The pipeline cannot guess which numbers are codes (`99` can be a real age, `-1` a real
temperature), so the config lists them, for each column type, and for single columns:

```yaml
input:
  missing_values:
    cat: -1              # one code
    ord: [-1, -9]        # several codes (e.g. "not collected" and "refused")
    continue: []         # none: only empty cells are missing
    heure: []
    columns:             # codes of single columns, added to the codes of their type ({} = none)
      <column a>: 9999
      <column b>: [0, 9]
```

- **Always missing**, whatever the list: an empty or blank cell and `#NOM?` (an Excel error). pandas already reads
  `NA`, `N/A`, `NaN`, `null`, `None` and `#N/A` as empty.
- **Numbers are compared as numbers:** the code `-1` matches the cells `-1`, `-1.0` and ` -1 `. A text code matches
  that exact text, spaces around removed (`NR` matches `NR`, not `nr`).
- **All four types must be written**; `[]` means no code. An unknown type, `true`/`false` or an empty code is refused.
- **Codes of single columns** (`columns`). A code can mean "not collected" in one column and be a real answer in
  another column of the same type: `0` can be "not assessed" in one item and the lowest level of another, `9999`
  "does not know" in one measurement. List such a code under the column only. A column's codes are those of its
  type **plus** its own. The names are written in lower case, as the input names are read; a name that is not a
  typed column of the input stops the run (a column dropped by `max_missing` counts: it exists). `columns: {}` gives
  the same dataset, byte for byte, as before the setting existed. `columns` must be written, like every key: a config
  written before it existed stops with a message that gives the line to add, `columns: {}`.
- **A code not listed is a value.** With `continue: []`, a `-1` in a continuous column is the measurement -1: it is
  clipped, turned into a normal score and generated like any other value. If it means "not collected" in your
  files, list it, or the model learns it as a real measurement.
- **One rule everywhere.** The same cells are missing for the `max_missing` filter, the dominance filters, the
  cat/ord encoding, the continuous and time columns, and the raw values read by `evaluate_tails`.
- **Input only.** The processed dataset always writes missing as `-1` (cat/ord codes) or an empty cell (continuous
  and time columns), whatever the codes of the input.

`infer_data_types` runs before the types are known: give it the codes with `--missing-code` (repeatable,
e.g. `--missing-code -1 --missing-code -9`), and they are not counted as values while guessing. Without the option
only empty cells are missing, so a `-1` in a 0/1 column makes it a 3-level column. A code of one column only goes
in `--column-missing-code COLUMN=CODE` (repeatable, e.g. `--column-missing-code my_column=9999`): it is missing in
that column only. A column found in no file read stops the tool before the types file is written.

With `cat: -1, ord: -1, continue: [], heure: []` the processed dataset is the same, byte for byte, as before this
setting existed, except for three corrections: a cell written `-1.0` or ` -1 ` in a cat/ord column is now missing (before,
only the exact text `-1` was), a blank cell (spaces only) is missing instead of a category, and a `-1` in a continuous column now counts as an observed value for `max_missing`
and the continuous dominance check, as it already did for the training.

## Text in number columns: `input.text_to_number`, `input.decimal_comma`, `input.unread_text` (`deepsynth/preprocessing/text_to_number.py`)

**DeepSynth does not clean data.** It reads data that has already been through quality control. `text_to_number`
and `decimal_comma` are **temporary**: they exist only so that a run can read the same uncleaned input as earlier runs
and be compared with them, and they will be removed. Clean the data upstream instead. What stays is the alert,
`unread_text`.

A `continue` or `ord` column can hold text beside its numbers. Read as numbers, these cells are lost or misplaced:

| Cell | Type | Without the settings | Damage |
|---|---|---|---|
| `>60` | continue | read as missing | the most extreme patients disappear |
| `0 = never`, `1`, ..., `10` | ord | levels sorted as text: 0, 1, 10, 2 | wrong order |
| `0,85` | continue | read as missing | a valid value is lost |

```yaml
input:
  text_to_number:          # TEMPORARY: what each text answer is worth ({} = none)
    <column a>: {">60": 61}
    <column b>: {"0 = never": 0, "10 = always": 10}
    <column c>: {"last week": 1, "last year": 2, "more than a year ago": 3}
  decimal_comma: false     # TEMPORARY: true = "0,85" is 0.85
  unread_text: legacy      # legacy (as before) | stop
```

- **`text_to_number`** is applied first, before the column rules and the encoding, in `continue` and `ord` columns
  only. Texts are compared without the spaces around them. The cell becomes the number, so `>60` is trained as the
  highest value. Column c shows that this also gives the order of an ordinal column written in words.
- **Refused:** a text that is already a number, a column that is not a typed `continue` or `ord` column, and a text
  or a number that is a missing code of the column. A text that means "unknown" is a missing code
  (`input.missing_values.columns`), not a number. A number is what the cells are read as (pandas): `90_81` is a text,
  although Python reads it as 9081. The same holds for the missing codes.
- **Several spellings, one number:** `{"71-80": 75.5, "71 - 80": 75.5}` is accepted. The first spelling listed that
  the data holds is the one written back.
- **Written back.** `metadata.json` keeps, per column, the numbers to write back as their text (`written_as_text`).
  `decode_dataset` writes the text in place of the number in `synthetic_data_decoded.csv`, unless the real data also
  held that number written as a number: then the number is written. A continuous value is written back only when it
  is the number exactly (61, not 60.7). Every score reads the encoded table, which holds numbers only.
- **`decimal_comma: true`**: in `continue` and `ord` columns, a cell made of digits, one comma and digits is a decimal
  number (`0,85` is 0.85). A cell with a comma and a point (`1.000,5`) is never converted. `1,500` becomes 1.5: turn
  the setting on only if your files use the decimal comma.
- **`unread_text`**: a text cell still not a number after these two (a leading `<` is removed in `continue` columns,
  as before: `<5` is 5). `legacy` reads it as before (missing in a `continue` column; in an `ord` column every level
  is sorted as text) and prints the columns with their number of such cells. `stop` makes `build_dataset` stop with
  that list. Neither ever shows the texts. Your own terminal can show them:
  `python -m deepsynth.analysis.text_answers --config <config>` lists the texts not yet in `text_to_number`.
- **Clipping.** With `preprocessing.clip_percentiles` above 0 and below 100, a value given by `text_to_number` (61 for
  `>60`) is clipped like any other when it is beyond the upper percentile.
- With `text_to_number: {}`, `decimal_comma: false` and `unread_text: legacy`, the processed dataset is the same, byte
  for byte, as before these settings existed; only the warning on the text left is new.

## Totals computed after the generation: `decoding.derived_columns` (`deepsynth/preprocessing/derived_columns.py`)

**Temporary.** Totals that are sums of items are typical of questionnaires, the data of the current comparison.
DeepSynth is meant to be generic, so this setting is kept for now only; whether it stays will be decided later.

A total generated next to its items does not match them. With this setting it is not generated: it is computed at the
end from the decoded items.

```yaml
decoding:
  derived_columns:           # TEMPORARY ({} = none)
    <total>:
      constant: 0
      items:
        <item 1>: 1                                           # a number item: its weight
        <item 2>: {weight: 1, values: {"yes": 1, "no": 0}}    # a text item: its weight and what each answer is worth
```

total = constant + sum of weight x item. If an item is missing, the total is missing.

- **Training.** The total keeps its type in the types file but is taken out of the training (it is not in
  `dataset.csv`, in any score, or in `evaluate_tails`). The items are trained as usual: a text item stays a text column
  for the model, its `values` are used only to compute the total.
- **Checks in `build_dataset`**, on the cells as read (after `input.text_to_number`, before any clipping). It stops,
  naming the columns and never a value, if a total or an item is not a typed `cat`, `ord` or `continue` column of the
  input; if a cell of a total is not a number, or a cell of an item is neither a number nor a text of its `values`
  (missing codes are missing); if no patient has a total and all its items, or one of them does not match the formula
  (tolerance 0.000001: it gives the share that match; `deepsynth.analysis.score_formula` finds the weights); and if an
  item is left out by the column rules, since the synthetic data would have no value for it.
- **Refused in the config:** a total among its own items, a total that is an item of another total, a total that is
  a conditioning column. A text of `values` cannot be a number (a number is read as itself).
- **At the end.** `decode_dataset` computes each total from the decoded items and adds it to
  `synthetic_data_decoded.csv` only. It also writes the totals and their items, as numbers, in
  `diffusion/derived_totals_synthetic.csv`; `build_dataset` writes the real ones in `processed/derived_totals_real.csv`.
- **Report.** Every existing section and score is unchanged. A section of its own, **Totals computed after
  generation**, compares the two files: the distributions (plot, mean, standard deviation, quantiles, missing share),
  the share of patients beyond the real 1st, 5th, 95th and 99th percentiles, and the Spearman correlation of each total
  with each of its items, real against synthetic. An extreme total needs several high items in the same patient, so
  this shows whether the links between the items were kept.
- With `derived_columns: {}`, nothing changes: no file, no metadata entry, no report section.

## Normal scores: `preprocessing.normal_score` (`deepsynth/preprocessing/normal_score.py`)

The models learn bell-curve scores, not original units. Each column gets its own mapping, fitted on its own
patients: the median patient gets about 0, a patient above 98 % of the others about +2.

| Setting | What each column gets |
|---|---|
| `sklearn_quantile` | scikit-learn's quantile transform, for every column. This is what every run did before the setting existed. |
| `mid_rank` | mid-rank scores, for every column: tied patients share the score of their middle rank. |
| `auto` | decided **per column, from its own data**: scikit-learn first; if it puts any patient of the column on −5.2 or +5.2, that column is refitted with mid-rank, otherwise it keeps the scikit-learn scores unchanged. |

**Why `auto` exists.** scikit-learn can put patients on −5.199 or +5.199, a fixed bound of its code where a bell
curve has 1 patient in 10 million. The models cannot reproduce such an isolated spike. On the float32 values of
`build_dataset` it happens to:
- the lowest level of a column whose lowest value is 0 or small (Likert items, sum scores, counts), often
  10–50 % of its patients;
- every patient of a constant column whose value is 0 or small;
- both levels of a 0/1 column;
- the lowest and the highest patient of a column that is not clipped.

On an ordinary clipped column (age, BMI, most lab values) it does not happen, and mid-rank would give almost the
same scores anyway.

**Example.** A sleep item 0–4 with 25 % of the patients at 0. scikit-learn: those patients at −5.2, the next level
at −0.3. Mid-rank: those patients at −1.15, next to the others.

**Back to original units (mid-rank).** Each distinct value owns a range of ranks: in a column with 26 % of the
patients at 0 and 4 % at 1, the value 0 owns the ranks 0–26 % and 1 owns 26–30 %. A generated score z has the rank
Φ(z) and gives back the value whose range holds it: −0.85 (rank 19.8 %) gives 0. Linear interpolation between the two
scores would give 0.51, and only about half of the floor would come back. Consequences:
- a floor or ceiling level comes back with its real share, and a training score gives back exactly its own value;
- the output holds only values that exist in the training data: integers stay integers, and a value held by a
  single patient can be generated again (a privacy question, see [Open questions](#open-questions));
- the ranges are rebuilt from the saved scores, so transformers saved by earlier runs give the same result.

scikit-learn's transform (`sklearn_quantile`) is unchanged: it still interpolates between its quantiles.

**What you see.** `build_dataset` prints the choice, with names and shares only, e.g.:
```
Normal score (preprocessing.normal_score: auto): 4 of 20 columns use mid_rank, 16 use sklearn_quantile.
  switched to mid_rank (share of patients at +-5.2 with sklearn_quantile): item_a 25.0%, score_b 12.0%, ...
```
(made-up column names and shares)
The same is saved in `processed/normal_scores.json` (for every setting: method, share at ±5.2 with scikit-learn,
reason) and shown in the report, section **Preprocessing**, one row per column. Older experiments have no such
file; the section then says that every column used `sklearn_quantile`.

To measure the problem on an existing experiment without rerunning it: `deepsynth/analysis/bound_counts.py`
([DIAGNOSTIC.md](DIAGNOSTIC.md)).

## Outputs, in `processed/` of the experiment

- `dataset.csv`: row 0 = the type of each column, then one row per patient. Columns in this order: patient id
  (`input.patient_id_name`), continuous, time (`_sin`, `_cos`), categorical, ordinal. With `column_rules:
  keep_dominant`, the categorical block also holds the `<name>__observed` helper columns (see above).
- `metadata.json`: the lists of continuous, ordinal, categorical and time columns, and for each categorical or
  ordinal column its legend (code -> original value; `-1` = missing), and `few_level_continuous` (see above). Some
  keys are written only with their setting:
  - `written_as_text`: with `input.text_to_number`, the numbers to write back as their text, per column;
  - `column_rules`, `not_learned` and `written_back`: with `column_rules: keep_dominant`, the setting, the columns
    not trained (name, rule and count, no value) and what `decode_dataset` writes back;
  - `derived_columns`: with `decoding.derived_columns` (see below).
- `quantile_transformers.pkl`: the fitted normal-score transformer of each continuous and time column (scikit-learn
  or mid-rank, as `normal_scores.json` says).
- `normal_scores.json`: the normal score of each continuous and time column, and why (see above).
- `derived_totals_real.csv`: with `decoding.derived_columns` only (temporary), the real totals and their items as
  numbers (see above); `metadata.json` then also holds the formulas (`derived_columns`).

`decode_dataset` uses `metadata.json` and `quantile_transformers.pkl` to turn the synthetic table back into the
original units and labels (`diffusion/synthetic_data_decoded.csv`).

## How to run it

In the pipeline: `python run_pipeline.py --config my_run.config.yaml` (it is the first step).

Alone, on an existing experiment folder (for example to try other preprocessing settings):

```bash
python -m deepsynth.preprocessing.build_dataset --config my_run.config.yaml --experiment experiments/<folder>
python -m deepsynth.preprocessing.build_dataset --config my_run.config.yaml --experiment experiments/<folder> \
       --set preprocessing.max_missing=0.9
```

`--set` changes one setting of the config for this run only.

## Open questions

- **Rare values given back.** With `mid_rank`, the output holds only values of the training data, so a value held by
  a single patient can be generated again. Whether this is a re-identification risk, and what to do about it, is not
  decided yet.
- **The value of `preprocessing.min_observed`.** There is no standard number (see [Which columns are
  trained](#which-columns-are-trained-preprocessingcolumn_rules-deepsynthpreprocessingcolumn_rulespy)); the value to use is not decided yet.

What was changed on this branch, and why: [EXTREMITIES_BRANCH_HISTORY.md](../EXTREMITIES_BRANCH_HISTORY.md).
