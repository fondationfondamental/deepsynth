# Preprocessing: `deepsynth/preprocessing/`

The first step of the pipeline, `build_dataset`. It turns the raw CSV files into the encoded dataset the two VAEs
are trained on, and keeps what is needed to turn encoded data back into the original units and labels.

## Files

```
deepsynth/preprocessing/
├── build_dataset.py     the step build_dataset: raw CSV files -> processed/ of the experiment
├── check_input.py       the checks of the input files against the config (dry run, and start of every run)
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

1. **Read** the CSV, or every table of the folder, keeping the patient id and the typed columns. Columns with more
   than `preprocessing.max_missing` missing values are dropped (in tables mode, table by table).
2. **Tables mode:** keep the selected visit of each patient (`input.visit`), then join the tables on the patient id
   (a patient missing from one table is dropped). In both modes the rows are then sorted by patient id.
3. **Continuous columns** (`continue`): a leading `<` is removed (`<5` -> 5). With
   `preprocessing.continuous_dominance: drop`, a column where one value is more than `preprocessing.max_dominance`
   of its observed values (missing and `-1` left out) is dropped: it carries little more than its missing pattern
   (e.g. a score that happens to be the same for every observed patient of a dataset). With `keep` (the behaviour
   before this setting existed) it stays. Either way such columns are printed, with their share, never the value.
   No column is named in the code: the rule is decided on the data of each run. Then the values are clipped to the
   percentiles `preprocessing.clip_percentiles`, then turned into **normal scores** (see the next section).
   Missing values stay missing.
4. **Time columns** (`heure`): each becomes two columns, `<name>_sin` and `<name>_cos`, turned into normal scores
   like the continuous columns.
5. **Categorical and ordinal columns** (`cat`, `ord`): a column where one value is more than `preprocessing.max_dominance`
   of its non-missing values is dropped; the others are encoded as integer codes (0, 1, 2, ...). Missing = `-1`.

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
  single patient can be generated again (a privacy question, see `docs/PREPROCESSING_FIXES_PLAN.md`, open decisions);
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
  (`input.patient_id_name`), continuous, time (`_sin`, `_cos`), categorical, ordinal.
- `metadata.json`: the lists of continuous, ordinal, categorical and time columns, and for each categorical or
  ordinal column its legend (code -> original value; `-1` = missing).
- `quantile_transformers.pkl`: the fitted normal-score transformer of each continuous and time column (scikit-learn
  or mid-rank, as `normal_scores.json` says).
- `normal_scores.json`: the normal score of each continuous and time column, and why (see above).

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
