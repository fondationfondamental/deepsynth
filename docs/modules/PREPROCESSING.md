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
3. **Continuous columns** (`continue`): a leading `<` is removed (`<5` -> 5), the values are clipped to the
   percentiles `preprocessing.clip_percentiles`, then quantile-transformed to a normal distribution
   (`preprocessing.quantile_transformer.n_quantiles` and `.seed`). Missing values stay missing.
4. **Time columns** (`heure`): each becomes two columns, `<name>_sin` and `<name>_cos`, quantile-transformed like
   the continuous columns.
5. **Categorical and ordinal columns** (`cat`, `ord`): a column where one value is more than `preprocessing.max_dominance`
   of its non-missing values is dropped; the others are encoded as integer codes (0, 1, 2, ...). Missing = `-1`.

## Outputs, in `processed/` of the experiment

- `dataset.csv`: row 0 = the type of each column, then one row per patient. Columns in this order: patient id
  (`input.patient_id_name`), continuous, time (`_sin`, `_cos`), categorical, ordinal.
- `metadata.json`: the lists of continuous, ordinal, categorical and time columns, and for each categorical or
  ordinal column its legend (code -> original value; `-1` = missing).
- `quantile_transformers.pkl`: the fitted quantile transformer of each continuous and time column.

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
