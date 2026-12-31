# START HERE

DeepSynth generates synthetic clinical tabular data: 2 VAEs (categorical / continuous) -> fusion -> latent diffusion -> decode.

## Documentation

This page explains how to install, configure and run the pipeline. The detailed documentation of the code and of
each part of the method is in the `docs/` folder:

- `docs/ARCHITECTURE.md`: how the code is organised (the `deepsynth/` package) and how the pipeline runs.
- `docs/modules/`: one page per part of the method, with its files, its steps, its settings and what the code does:
  - `PREPROCESSING.md`: from the raw CSV files to the processed dataset;
  - `VAE_CAT.md`: the categorical/ordinal VAE;
  - `VAE_CONT.md`: the continuous VAE;
  - `JOINT_PIPELINE.md`: the fusion of the two latent spaces, and the decoding back to a table;
  - `CROSS_ATTENTION.md`: the fusion module (`LatentFusion`) itself;
  - `DIFFUSION.md`: the conditional diffusion model;
  - `DIAGNOSTIC.md`: the two diagnostic steps, quality at each stage (`evaluate_stages`) and the latent spaces of the VAEs (`evaluate_latents`).
- `SCIENCE_NOTES.md` (at the root): the open scientific questions, to decide.

## Install

```bash
python install.py                # needs Python 3.10 (3.11+ will not work)
source .venv/bin/activate        # in every new terminal, before anything else
```

- `--force`: delete `.venv` and rebuild.
- `--update`: after editing `requirements.txt` (also automatic if it is newer than the lock).
- Log: `install_log.txt`.
- No Python 3.10? `conda create -n deepsynth python=3.10` or `pyenv install 3.10.12`.
- Optional, macOS only: `brew install libomp` (for `xgboost`).

`requirements.txt` = direct libraries (edit this). `requirements.lock` = every package pinned (generated, installed by `install.py`, commit both). The lock stops sub-dependencies from drifting and breaking the old pins.

Everything (the pipeline, a single step, the tests) runs from the repository root inside the activated `.venv`. No need to install a package by hand: add its pin to `requirements.txt` and run `python install.py`.

## Test

```bash
python -m pytest                 # ~1.5 min, includes two whole-pipeline runs on fake data
python -m pytest -m "not slow"   # the same without the whole-pipeline runs (~15 s)
```

## Configure

Copy `run.config.example.yaml` to `my_run.config.yaml` (git ignores `*.config.yaml`) and fill it in. It is a YAML file with sections (`run`, `input`, `preprocessing`, `conditioning`, `vae`, `fusion`, `diffusion`, `decoding`, `report`, `privacy`, `tails`). **Every key is required** (no defaults), so the config is a complete record of the run. The `input` section describes your data files: see [Input data](#input-data) below.

`vae.categorical_search` and `vae.continuous_search` list the candidate values each VAE's grid search tries (several values = searched, one value = fixed). `vae.categorical_fallback` and `vae.continuous_fallback` give one value per setting, used only if its search phase is skipped and, in phase 1, for the settings no phase has chosen yet. `vae.categorical_training` and `vae.continuous_training` hold the fixed training settings of each VAE (learning rate, patience, number of runs, seed, ...), used by its search and its final training. `vae.categorical_score` and `vae.continuous_score` hold the weights of the score that grades a trained VAE: it decides the search winner and which final run the later steps use. `vae.continuous_score` also sets what the score compares with the real values, the mixture mean or one draw from it (`decoded_values`), and can add their tail mass error (`tail_weight`, `tail_levels`; see docs/modules/VAE_CONT.md). `diffusion.search` lists the candidate values of the diffusion search (several = searched, one = fixed) and `diffusion.fallback` gives its starting values; the config comments say where the original values come from. The denoiser's layer widths are in these two blocks: `diffusion.search.hidden_layers` (a list of candidate denoisers) and `diffusion.fallback.hidden_layers` (used when phase 1 is skipped). The rest of the `diffusion` block (batch size, seed, `p_uncond`, guidance, clip, held-out shares, `num_samples` as a number or `real`, ...) is used identically by the search and the final run. The search scores its candidates on the decoded synthetic data: `score_tail_weight` adds the tail mass error at `score_tail_levels` to that score (0 = off). `diffusion.tail_weighting.*` makes the training batches draw patients with extreme values more often (`alpha: 0` = uniform batches; `deepsynth/diffusion/tail_weighting.py`). `report` sets the HTML report (which pairs get a scatter plot, correlation method, and the settings of its global scores: bins, number of pairs and triples, folds, seed). `privacy` sets the privacy step (share of real patients held out, attack splits, neighbours, decimals, seed). `tails` sets the step `evaluate_tails` (tail levels, quantiles, bootstrap, seed, and the thresholds of its sentences). Random seeds: `preprocessing.quantile_transformer.seed`, `vae.*_training.first_seed` (VAEs), `fusion.seed`, `diffusion.seed`, `decoding.seed` (every decoding), `report.seed`, `privacy.seed` and `tails.seed`; the same seeds on the same machine give the same results.

- Override a value: `--set fusion.epochs=100`

## Dry run: check everything before you run
```bash
python run_pipeline.py --config my_run.config.yaml --dry-run
```
It executes nothing and creates no folder. It takes seconds, so a mistake does not cost hours of training. It prints:

1. **The run**: the experiment folder, the input and the conditioning columns.
2. **Verification**, one line per check, each `OK` or `ERROR`:
   - `config`: every key is present and valid. A bad config is reported on its own, all problems together.
   - `input`: the files match the config (names row, types, patient id column, visit table, conditioning columns).
     Its warnings are listed under it. With a types file, the run section also shows, for each CSV, how many of
     its columns are used.
3. **The steps**, in order: name and what each does.

`ERROR` means a real run would stop before starting: the steps are not listed and the exit code is 2 (0 otherwise).
A real run prints the same verification first, and stops there on an `ERROR`.

Example (shortened):
```
Experiment   : experiments/2026-10-21_my-run/  (not created)
Input        : single CSV  data/my_data.csv  (patient id: id*)
Conditioning : sex, arm

Verification
  OK     config      every key is present and valid
  OK     input       files match the config (0 warnings)

  build_dataset            Build the processed dataset from the raw tables (encoded CSV, JSON legend, quantile transformers).
  search_categorical_vae   Search the settings of the categorical/ordinal VAE, phase by phase, and save the best configuration.
  ...

Dry run: nothing was executed, no folder was created.
```

## Run

Once the dry run shows no `ERROR`:

```bash
python run_pipeline.py --config my_run.config.yaml
```

Everything one run produces lives in `experiments/<YYYY-MM-DD>_<run-name>/` (a `_2`, `_3`... suffix is added if it exists): `config.yaml` (the settings used), `types.yaml` (a copy of the types file, if the config uses one), `logs/<step>.log` (the full output of each step), `processed/`, and one folder per part of the method (`vae_cat/`, `vae_continue/`, `joint_latents/`, `joint_latents_nocross/`, `diffusion/`).

The pipeline is `run_pipeline.py`; the code is the `deepsynth/` package. How it is organised: `docs/ARCHITECTURE.md`.

## Input data

The data is not in the repo: point `input.csv` or `input.dir` of the config to yours.

Every input CSV has: row 1 = column names, then one row per patient (or per visit). The type of each column (`cat`, `ord`, `continue`, `heure`) is given in one of two ways, chosen by `input.types_file` in the config:

- **a types file** (`types_file: types.yaml`): a YAML file with the type of each column of each CSV, generated by a tool and checked by you (see the next section). The CSV files have no type row.
- **row 2 of each CSV** (`types_file: null`): the row under the column names holds the types, as in the examples below.

To make the types file:

- **new data, no type row**: run `infer_data_types`, then check and edit its output ([Guess the column types, then check them](#guess-the-column-types-then-check-them));
- **data that already has a type row** (results already produced with it): run `infer_data_types`, then `type_row_to_yaml`, which moves row 2 into the types file so that the results are reproduced exactly ([CSV files that already have a type row](#csv-files-that-already-have-a-type-row-keep-your-past-results)).

Columns without a type are ignored. The separator (`,` `;` or tab) and the encoding are detected.

**Missing values.** An empty cell is missing, and so is `#NOM?` (an Excel error); `NA`, `N/A`, `NaN`, `null` and `#N/A` are read as empty. If whoever built your files wrote a code for "not collected" (`-1`, `-9`, `9999`, `NR`...), list it in the config, per column type:

```yaml
input:
  missing_values:
    cat: -1              # one code
    ord: [-1, -9]        # several codes
    continue: []         # none: only empty cells are missing
    heure: []
    columns: {}          # codes of single columns, added to their type's, e.g. {<column>: 9999}; {} = none
```

These are the codes **of your input files**; the processed dataset always writes missing as `-1` (cat/ord) or an empty cell (continuous, time). A code not listed is a real value: `-1` in a `continue` column with `continue: []` is the measurement -1. Details: [docs/modules/PREPROCESSING.md, Missing values](docs/modules/PREPROCESSING.md#missing-values-inputmissing_values).

**Text in number columns.** DeepSynth does not clean data: clean it before. A text cell left in a `continue` or `ord` column (`>60`, `0 = never`, `0,85`) is read as missing or sorted as text; `input.unread_text: stop` makes `build_dataset` stop and name these columns (without showing any text). `input.text_to_number` and `input.decimal_comma` read such cells as numbers, but they are **temporary**, kept only to compare with runs made on uncleaned data. Details: [docs/modules/PREPROCESSING.md, Text in number columns](docs/modules/PREPROCESSING.md#text-in-number-columns-inputtext_to_number-inputdecimal_comma-inputunread_text-deepsynthpreprocessingtext_to_numberpy).

**Totals of items (temporary).** A total that is a formula of its items (constant + sum of weight x item) can be left out of the training and computed after the generation from the decoded items, with `decoding.derived_columns`; `build_dataset` first checks the formula on the real data. This setting is **temporary** (DeepSynth is meant to be generic). Details: [docs/modules/PREPROCESSING.md, Totals computed after the generation](docs/modules/PREPROCESSING.md#totals-computed-after-the-generation-decodingderived_columns-deepsynthpreprocessingderived_columnspy).

The patient id: a column whose name starts with `input.patient_id_prefix`. It must have **no** type (an empty cell in row 2, or `ignore` in the types file), because it is not a variable (a typed id stops the run, and the dry run reports it). It can be a number or text (`1001` and `1001.0` are the same patient; `P0001` is fine too). It is renamed `input.patient_id_name` in `processed/dataset.csv`, so no input column may already have that name.

### The types file

```yaml
# a comment
"demography.csv":            # one entry per CSV file, named after the file (not its path)
  "usubjid": ignore          # one line per column: cat, ord, continue, heure, or ignore
  "sex": cat
  "age": continue
  # "comment": cat           # commented out: not used
"visits.csv": ignore         # a whole file can be ignore: it is not used as a data table
```

- A column is used only if it is listed with a type. `ignore`, a deleted line and a commented line (`#`) are the same: the column is not used, like an empty cell in row 2. The same holds for a whole file.
- An empty value (`"age":` with nothing after it) is an error, and so is an unknown type: comment the line out instead.
- Names are written in double quotes: YAML would read a bare `no`, `yes` or `null` as a boolean or nothing. Column names are compared in lower case, without the spaces around them, as the pipeline reads them.
- The dry run checks the file against the CSV files (see below), and a real run keeps a copy of it in the experiment folder.

### Guess the column types, then check them

Typing the type of every column by hand is slow and easy to get wrong, so a tool guesses it. Run it on your data (one CSV, or the folder of tables):

```bash
python -m deepsynth.preprocessing.infer_data_types data/my_data.csv -o types.yaml --id-prefix usubjid
python -m deepsynth.preprocessing.infer_data_types data/my_tables -o types.yaml --id-prefix usubjid \
       --ignore-prefix visitnum --ignore-file visits.csv
python -m deepsynth.preprocessing.infer_data_types data/my_data.csv -o types.yaml --id-prefix usubjid \
       --missing-code -1 --missing-code -9      # your "not collected" codes are not counted as values
```

It reads the files the way the pipeline does (same encoding and separator detection, same names row, same missing values) and writes a YAML file: one entry per CSV file, with the type of each column. The reason of a guess is written next to it as a comment (counts only: the tool never prints or writes a cell value).

```yaml
"demography.csv":
  "usubjid": ignore        # patient id
  "sex": cat
  "age": continue
  "sleep_score": ord       # guess: 4 integer values
  "free_comment": ignore   # text, 812 distinct values
"visits.csv": ignore       # --ignore-file
```

**Checking this file and choosing the columns is a necessary step, and it matters for the quality of the synthetic data.** The tool only sees the values, so it cannot know what a column means:

- `cat` or `ord` for a few integer values (`0, 1, 2, 3`) cannot be decided from the data: a severity is `ord`, a coded category is `cat`. The tool guesses `ord` and flags it.
- A wrong type changes what the models learn: an ordinal typed `cat` loses its order, a continuous variable typed `cat` becomes hundreds of categories, a coded category typed `continue` is treated as a quantity.
- The tool leaves a column as `ignore` when it has nothing to model (empty, one value, free text) or when you ask for it (patient id, `--ignore-prefix`). If you want such a column, write its type.

So, once the file is generated:

1. **Verify** every line that has a comment (the tool also lists them under "to check") and every guess you are not sure of.
2. **Fill in** the columns you want that the tool left as `ignore`, and correct the wrong types.
3. **Select the columns.** A column is used only if it is listed with a type (`cat`, `ord`, `continue`, `heure`). To leave one out, write `ignore`, delete its line, or comment it out with `#`: the three are the same. This holds for a whole file too, and it is the YAML equivalent of an empty cell in the type row.
4. **Point the config to it**: `input.types_file: types.yaml`, then run the dry run (`--dry-run`). It shows, for each CSV, how many of its columns are used, and stops on a problem.

With a types file, the pipeline:

- reads row 2 of each CSV as data: a CSV that still has its type row is an error (that row would be read as a patient);
- stops on a column of the types file that is not in its CSV (a typo: the column you meant to use would be missing);
- skips a table that is `ignore` or not listed (a warning says so for a table that is not listed), and never uses the visit table (`input.visit.table`) as a data table, even if the types file lists it;
- copies the types file into the experiment folder (`types.yaml`), so the run keeps a record of the types it used.

What the tool does with a column, in this order:

| The column... | Type |
|---|---|
| starts with `--id-prefix` (the patient id) or `--ignore-prefix` | `ignore` |
| has only missing values (empty, `NA`, `#NOM?`, a `--missing-code`), or one distinct value | `ignore` |
| has at least 95% of values like `8:30` or `08:30` | `heure` |
| is numeric with a value starting with `<`, or with decimals | `continue` |
| is numeric with whole numbers: 2 values at most / 3 to `--max-ord-levels` / more | `cat` / `ord` (a guess) / `continue` |
| is text with at most `--max-categories` distinct values | `cat` |
| is text with more distinct values (free text) | `ignore` |

A whole file is ignored when it matches `--ignore-file` (it is not even read), has no column starting with `--id-prefix` (it cannot be joined to the patients), or has no column left to model. A table that only has the patient id and one or two variables, such as a visit table, is flagged in the summary as a possible helper table.

| Option | Role |
|---|---|
| `-o`, `--output` | The YAML to write (required). An existing file is kept unless you give `--force`, so your edits are not lost. |
| `--id-prefix` | Name prefix of the patient id, like `input.patient_id_prefix`. |
| `--ignore-prefix` | Ignore the columns starting with this, e.g. the visit key. Repeatable. |
| `--ignore-file` | Ignore a whole file without reading it, e.g. `visits.csv` or `'visit*.csv'`. Repeatable. |
| `--keep-existing` | For a file that already has a type row, copy its labels instead of guessing. |
| `--max-ord-levels`, `--max-categories` | The two limits of the table (10 and 50 by default). |

### CSV files that already have a type row: keep your past results

Results already produced with types in row 2 can be reproduced exactly with a types file. Run the tool first, then move the type rows into its file:

```bash
python -m deepsynth.preprocessing.infer_data_types data/my_tables -o types.yaml --id-prefix usubjid
python -m deepsynth.preprocessing.type_row_to_yaml data/my_tables --types types.yaml
```

For each CSV that has a type row, `type_row_to_yaml`:

- writes `<name>_duplicate.csv` next to it: the same file without the type row (every other line is kept byte for byte). The original is not changed.
- replaces the entry of `<name>.csv` in `types.yaml` by an entry for `<name>_duplicate.csv`:
  - a column typed in row 2 gets **the type of row 2**, even if the tool detected another one: that is the type your results used;
  - a column with an empty cell in row 2 is **commented out**, with the type the tool detected inside the comment (`# "comment": cat`): visible, not used.

Every other entry of `types.yaml` is kept as it is written. A cell of a type row that is not a type label stops the script before anything is written, and a CSV already moved by an earlier run is left as it is.

Then:

1. **Check the CSV files that had no type row.** The script leaves them as they are, so they keep the types the tool detected and **would be used**, while row 2 left them out (a table without a typed column is skipped). To reproduce past results, set each of them to `ignore` in `types.yaml` (e.g. `"<table>.csv": ignore`). The visit table is the exception: it is never used as a data table.
2. **Point the config to the duplicates**: `input.types_file: types.yaml`, and `input.csv: data/my_data_duplicate.csv` (single CSV) or `input.dir` to the folder of the duplicates (tables). In tables mode you can move the duplicates and the visit table to a folder of their own: otherwise the originals, still in the folder, are skipped with a warning each (they are not in `types.yaml`).
3. **Run the dry run.** For each CSV it shows how many columns are used: compare with what row 2 selected.
4. **Check that the processed data is the same**, in a few minutes, before a full run: build it alone and compare it with the processed data of the earlier run (`<REF>` is that run's folder):

```bash
mkdir -p experiments/check_types/processed
python -m deepsynth.preprocessing.build_dataset --config my_run.config.yaml --experiment experiments/check_types
cmp experiments/check_types/processed/dataset.csv experiments/<REF>/processed/dataset.csv && echo "dataset.csv identical"
cmp experiments/check_types/processed/metadata.json experiments/<REF>/processed/metadata.json && echo "metadata.json identical"
```

If both are identical, every later step gets the same input. A full run can then be compared with `tests/reproducibility/compare_experiments.py`.

### `input.mode: single`: one CSV, one row per patient

The examples below have their types in row 2 (`types_file: null`). With a types file, remove that row.

```
usubjid,sex,arm,age,sleep_score
,cat,cat,continue,ord
1001,F,A,34,2
1002,M,B,51,
```

```yaml
input:
  mode: single
  csv: data/my_data.csv
  patient_id_prefix: usubjid
  patient_id_name: patient_id
  types_file: null          # or the types file, e.g. types.yaml
```

### `input.mode: tables`: a folder of CSVs, one visit kept per patient

Each table has the patient id, a visit column, and its variables. A visit table (no type row) says which visit to keep for each patient:

```
visits.csv                    demography.csv
usubjid,visitnum,id_visit     usubjid,visitnum,sex,arm,age
1001,1,1                      ,,cat,cat,continue
1001,2,2                      1001,1,F,A,34
1002,1,2                      1001,2,F,A,35
                              1002,1,M,B,51
```

```yaml
input:
  mode: tables
  dir: data/my_tables
  patient_id_prefix: usubjid
  patient_id_name: patient_id
  types_file: null          # or the types file, e.g. types.yaml
  visit:
    table: visits.csv       # the visit table, inside dir
    column: id_visit        # for each patient, keep the visit where id_visit == value
    value: 2
    key_prefix: visitnum    # the visit column of every table (found by the start of its name)
    key_name: visit_key     # its temporary name while visits are compared (not in the output)
```

With these files, patient 1001 keeps `visitnum` 2 (age 35) and patient 1002 keeps `visitnum` 1 (age 51). Then all the tables are joined on the patient id: a patient missing from one table is dropped. A table without a typed column, or without a patient-id column, is skipped (with a types file: also a table that is `ignore` or not listed). If the tables already have one row per patient, write `visit: null`. Visit keys can be numbers or text (`2`, `V2`).

### What the first step does with it

`build_dataset` (`deepsynth/preprocessing/build_dataset.py`):
- `column_rules: drop_dominant` (the rules before this setting): drops columns with more than `max_missing` missing
  values, and cat/ord columns where one value exceeds `max_dominance` (continuous columns too with
  `continuous_dominance: drop`). `keep_dominant`: judges each column once on the final table: too few observed
  patients (`max_missing`, `min_observed`) = left out; one single value = not trained, written back in the output;
  anything else, even 99 % one value = trained (docs/modules/PREPROCESSING.md);
- continuous: clipped to `clip_percentiles`, then mapped to N(0, 1) by `normal_score`: `auto` decides per column
  (details: docs/modules/PREPROCESSING.md), or one method for all: `sklearn_quantile` (today;
  can send a floor level at 0 or a small constant to ±5.2) or `mid_rank` (each value gets the normal quantile of its
  mid-rank; `deepsynth/preprocessing/normal_score.py`);
- cat/ord: integer-encoded, missing = -1 (whatever the code in the input, see `input.missing_values`);
- time (`heure`): sin/cos.

Outputs (in `processed/`): the dataset (row 0 = the type of each column), a JSON legend (code -> original value), the fitted quantile transformers, `normal_scores.json` (the normal score used for each continuous column, and why), and, with `decoding.derived_columns` only, `derived_totals_real.csv` (the real totals and their items, as numbers). `--dry-run` tells you right away if a conditioning column is missing or untyped.

## Pipeline steps (in order)

The 23 steps of `run_pipeline.py`, in 6 blocks:

1. `build_dataset`: preprocessing (see [Input data](#input-data))
2. `search_categorical_vae` / `train_categorical_vae` / `check_categorical_vae`: VAE for categorical + ordinal variables (hyperparameter search, several training runs, reconstruction check)
3. `search_continuous_vae` / `train_continuous_vae` / `check_continuous_vae`: the same for continuous variables
4. `copy_latents`, `train_fusion`, `encode_baseline` / `check_baseline`, `encode_with_fusion` / `check_fusion`: the cross-attention fusion of the two latent spaces, and a baseline without fusion, each with a reconstruction check
5. `prepare_conditions`, `search_diffusion`, `run_diffusion`, `decode_synthetic`: conditioning variables, hyperparameter search, training and sampling of the diffusion model, then the synthetic table
6. Evaluation and report:
   - `evaluate_fidelity`: marginal (JSD, Wasserstein), structural (correlation Frobenius norm) and global (MMD, Fréchet distance) fidelity; scores saved in `diffusion/fidelity_scores.json`
   - `evaluate_stages`: the same fidelity scores for the table of every stage (the checks of the two VAEs, of the baseline without fusion and of the fusion, then the synthetic table), to see which stage loses quality; scores saved in `diffusion/stage_scores.json`
   - `evaluate_tails`: the extreme values (tails) of the continuous variables at every stage, against the real data before the preprocessing clip (tail mass ratios with a bootstrap noise floor, quantile errors, tail Wasserstein, ordinal extreme levels; `tails` block of the config, metrics explained in `docs/TAIL_METRICS.html`); scores saved in `diffusion/tail_scores.json`, the same section as a page of its own in `diffusion/tail_report.html`. Runs alone on an existing experiment: `python -m deepsynth.evaluation.tails --config <config> --experiment experiments/<folder>`
   - `evaluate_latents`: the latent space of each VAE. All the real patients are encoded again with the chosen run, and each latent dimension gets its KL against N(0, 1); a dimension with a KL below `vae.*_score.dead_dim_threshold` carries no information (dead). Scores saved in `diffusion/latent_scores.json`
   - `evaluate_privacy`: exact matches, distance to the closest record and NNDR against a held-out real baseline, membership-inference attack (`privacy` block of the config); scores saved in `diffusion/privacy_scores.json`
   - `write_report`: `diffusion/report.html`, a self-contained HTML report. It shows the scores of the five steps above (fidelity and privacy, extreme values, latent spaces of the VAEs, quality at each stage), its own global scores (accuracy of the binned distributions of single variables, pairs and triples; discriminator AUC; identical rows and distances, each next to a real-vs-real reference), the distribution of every variable (real vs synthetic) and the correlation matrices, with a scatter plot for each pair whose correlation is not preserved (`report` block of the config).

Any step can run alone on an existing experiment folder, e.g. `python -m deepsynth.report.generate --config my_run.config.yaml --experiment experiments/<folder>`.

How the models work (details in `docs/modules/`):

- **Cat/ord VAE** (`deepsynth/vae_cat/`): embeddings + presence mask; loss = cross-entropy + mask BCE + beta x KLD, with a PI controller adapting beta from the gap between the KLD and its target (`target_kld`). The sign of that gap is `vae.categorical_training.beta_error_sign`. With the example value `target_minus_kld` (the behaviour before this setting), a KLD below its target raises beta, which pushes the KLD further away from the target. `kld_minus_target` raises beta when the KLD is above its target, which brings it back toward the target (`update_beta` in `deepsynth/vae_cat/model.py`; `SCIENCE_NOTES.md`, §21).
- **Continuous VAE** (`deepsynth/vae_continue/`): Gaussian-mixture negative log-likelihood loss, plus an optional quantile term on values drawn from the mixtures: a sorted comparison with the real values of the batch, the tail ranks weighted more (`quantile_loss_weight`, 0 = off; `quantile_tail_share`, `quantile_tail_boost`). Three more settings of `vae.continuous_training`:
  - `missing_head_input`: what the head that predicts the missing cells reads. `latent_and_pattern` (as before): the latent and the real pattern, so it can copy it. `latent`: the latent only; at generation the missing cells are chosen first, then the values are decoded with that pattern.
  - `min_component_std`: the smallest width of each Gaussian of the mixture, in normal scores (0 = no minimum, as before).
  - `reconstruction_average`: `cells` (as before: every observed cell weighs the same, so a column with few observed cells weighs little) or `columns` (each column averaged over its own observed cells, then the columns averaged).
- **Fusion** (`deepsynth/fusion/`): cross-attention merges the two latent spaces into one joint latent.
- **Diffusion** (`deepsynth/diffusion/`): TabDDPM in the joint latent space, conditioned on the conditioning columns with classifier-free guidance. No whitening is applied (the latents are normalised in `deepsynth/fusion/encode.py`).
- **Decoding** (`decode_synthetic`): synthetic latents go back through both VAE decoders; cat/ord values are sampled with a temperature (`decoding` block of the config). `decoding.checks_draw` sets how the check steps pick the cat/ord values: `false` = the most probable one, `true` = drawn like the final table. `decoding.derived_columns` (**temporary**) computes totals from the decoded items after the generation; they are written in `synthetic_data_decoded.csv` (and, with their items, in `diffusion/derived_totals_synthetic.csv`), never trained.

Each VAE is trained several times (one run per seed). Every later step uses the same run of each VAE: the lowest score among the runs whose beta controller converged, chosen by `deepsynth/utils/vae_runs.py` and printed in each step's log. Each run is a different network, so its latents are always decoded with its own checkpoint.

## What is in the config, and what stays in the code
The config holds everything you may want to change to run or tune an experiment: the input and preprocessing, the conditioning, the VAE searches (`*_search`, `*_fallback`), the VAE training (`*_training`) and score (`*_score`), the fusion, the diffusion, the decoding, the report and the privacy step. None of it is built into the code, and the config saved in each experiment folder is a complete record of the run.

A few numbers stay in the code on purpose, because they are not experiment settings:

1. **Network structure** (how deep the networks are). Changing it changes the shape of the saved weights, so earlier checkpoints would no longer fit. The sizes that do vary (`hidden_dim`, `z_dim`, `emb_dim`, mixture components, token counts) are config settings, and every later step reads them back from the saved weights.
   - Categorical VAE encoder: 2 residual blocks with dropout 0.1, in `deepsynth/vae_cat/model.py` (`ResidualMLP`, built with `n_layers=2`).
   - Continuous VAE encoder: a transformer block of 2 layers (one head, because each patient is a single item) with a feed-forward layer 4 times wider, in `deepsynth/vae_continue/model.py` (`TransformerBlock`).
   - Fusion: the layer structure (attention, normalisation, feed-forward, output projections starting at zero), in `deepsynth/fusion/cross_attention.py` (`LatentFusion`).
2. **Numerical safety**: tiny numbers that avoid dividing by zero or overflowing, such as the `1e-8` and `1e-6` in normalisations and ratios (`deepsynth/fusion/cross_attention.py` and `train.py`, both VAEs' `model.py` and `search.py`) and the limits on the width of the Gaussians of the continuous VAE (`deepsynth/vae_continue/model.py`: the log-width is clamped to [-5, 5] in `decode_from_latent`, the width to [1e-4, 1e4] in the loss). A minimum width on top of that clamp is a config setting (`vae.continuous_training.min_component_std`).
3. **The shape of the correlation loss** of both VAEs, in `ssim_correlation_loss` (`deepsynth/vae_cat/model.py`) and `ssim_correlation_loss_cont` (`deepsynth/vae_continue/model.py`): the Gaussian window (up to 7, width 1.5), and a block term (0.1) that is only used when questionnaire groups are given (the pipeline gives none). Its weight and thresholds are config settings.
4. **The shape of the VAE score**: how the latent variance is normalised (`latent_var / (latent_var + 1)`) in `evaluate_model` of both VAEs' `search.py`. The weights of the score are config settings.
5. **Diffusion training and sampling** (`deepsynth/diffusion/train.py`, `sample.py`, `utils.py`, `run.py`). The config holds the settings you tune (steps, learning rate, noise schedule, layer widths, dropout, guidance, ...); these are fixed in the code:
   - Optimizer AdamW; the learning rate falls linearly to 0 over the steps; gradient norm clipped to 1.0.
   - The weights used for sampling are a moving average of the training weights (rate 0.999, updated every step).
   - Denoiser: an MLP. With a conditioning file it is the conditioned MLP with classifier-free guidance (`mlp_multicond`), without one a plain MLP. The latents are not re-normalised (all transformations are off, `latent_transform_config` in `deepsynth/diffusion/utils.py`).
   - At sampling time the conditioning dropout is switched off (`p_uncond = 0`); the guidance strength is `cfg_scale` from the config.
   - Correlation term of the loss (only when `diffusion.correlation_weight` > 0): predictions clamped to [-6, 6] and a variance penalty divided by 25.
   - Logging every 100 steps, printed (to the step's log) every 500. `ema_every` (1000) in `train.py` is never read.
   - The functions `train` and `sample` default to `cuda:1`, but `run.py` and the search always give them their own device (`cuda` if available, else `cpu`), so that default is never used.

## Libraries

- Core: `torch` (models), `numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`, `seaborn`, `plotly`, `networkx`, `libzero` (seeding), `rtdl`, `category-encoders`, `PyYAML` (run config), `tomli`/`tomli-w` (TabDDPM configs), `icecream`, `tqdm` (progress bars), `pytest` (tests).
- Evaluation: `xgboost` (TSTR/TRTR, optional).
- Pinned but not imported by the package: `optuna`, `imbalanced-learn`, `catboost`, `skorch`, `dython`, `pyarrow`, `rdt`.

## Notes

- `SCIENCE_NOTES.md`: open scientific questions (for example, there is no holdout of patients from the training, so privacy cannot be tested the standard way).
- The detailed documentation: see [Documentation](#documentation) at the top of this page.
