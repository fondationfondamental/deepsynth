# START HERE

DeepSynth generates synthetic clinical tabular data: 2 VAEs (categorical / continuous) -> fusion -> latent diffusion -> decode.

## Install

```bash
python install.py                # needs Python 3.10 (3.11+ will not work)
source .venv/bin/activate
export PYTHONPATH=.
```

- `--force`: delete `.venv` and rebuild.
- `--update`: after editing `requirements.txt` (also automatic if it is newer than the lock).
- Log: `install_log.txt`.
- No Python 3.10? `conda create -n deepsynth python=3.10` or `pyenv install 3.10.12`.
- Optional, macOS only: `brew install libomp` (for `xgboost`).

`requirements.txt` = direct libraries (edit this). `requirements.lock` = every package pinned (generated, installed by `install.py`, commit both). The lock stops sub-dependencies from drifting and breaking the old pins.

## Configure

Copy `run.config.example.yaml` to `my_run.config.yaml` (git ignores `*.config.yaml`) and fill it in. It is a YAML file with sections (`run`, `input`, `preprocessing`, `conditioning`, `vae`, `fusion`, `diffusion`, `decoding`). **Every key is required** (no defaults), so the config is a complete record of the run. `vae.categorical_search` and `vae.continuous_search` list the candidate values each VAE's grid search tries (several values = searched, one value = fixed). `vae.categorical_fallback` and `vae.continuous_fallback` give one value per setting, used only if its search phase is skipped and, in phase 1, for the settings no phase has chosen yet. `vae.categorical_training` and `vae.continuous_training` hold the fixed training settings of each VAE (learning rate, patience, number of runs, seed, ...), used by its search and its final training. `vae.categorical_score` and `vae.continuous_score` hold the weights of the score that grades a trained VAE: it decides the search winner and which final run the later stages use. `diffusion.search` lists the candidate values of the diffusion search (several = searched, one = fixed) and `diffusion.fallback` gives its starting values; the config comments say where the original values come from. The rest of the `diffusion` block (layers, batch size, seed, `p_uncond`, guidance, clip, held-out shares, `num_samples` as a number or `real`, ...) is used identically by the search and the final run, and the search scores its candidates on the decoded synthetic data. `report` sets the HTML report of the last stage (which pairs get a scatter plot, correlation method, and the settings of the global scores: bins, number of pairs and triples, folds, seed). Random seeds: `vae.*_training.first_seed` (VAEs), `fusion.seed`, `diffusion.seed` and `decoding.seed` (every decoding); the same seeds on the same machine give the same results.

- Override a value: `--set fusion.epochs=100`

## Dry run: check everything before you run
```bash
python run_pipeline.py --config my_run.config.yaml --dry-run
```
It executes nothing and creates no folder. It takes seconds, so a mistake does not cost hours of training. It prints:

1. **The run**: the experiment folder, the input and the conditioning columns.
2. **Verification**, one line per check, each `OK` or `ERROR`:
   - `config`: every key is present and valid. A bad config is reported on its own, all problems together.
   - `input`: the files match the config (names row, type row, patient id column, visit table, conditioning columns).
     Its warnings are listed under it.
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

Everything one run produces lives in `experiments/<YYYY-MM-DD>_<run-name>/` (a `_2`, `_3`... suffix is added if it exists): `config.yaml` (the settings used), `logs/`, `processed/`, and one folder per stage.

The runner code is in `scripts/pipeline/` (`config.py`, `preflight.py`, `stages.py`, `runner.py`).

## What is in the config, and what stays in the code
The config holds everything you may want to change to run or tune an experiment: the input and preprocessing, the conditioning, the VAE searches (`*_search`, `*_fallback`), the VAE training (`*_training`) and score (`*_score`), and the fusion. None of it is built into the scripts, and the config saved in each experiment folder is a complete record of the run.

A few numbers stay in the code on purpose, because they are not experiment settings:

1. **Network structure** (how deep the networks are). Changing it changes the shape of the saved weights, so earlier checkpoints would no longer fit. The sizes that do vary (`hidden_dim`, `z_dim`, `emb_dim`, mixture components, token counts) are config settings, and every later stage reads them back from the saved weights.
   - Categorical VAE encoder: 2 residual blocks with dropout 0.1, in `scripts/vae_cat/vae_tabular.py` (`ResidualMLP`, built with `n_layers=2`).
   - Continuous VAE encoder: a transformer block of 2 layers (one head, because each patient is a single item) with a feed-forward layer 4 times wider, in `scripts/vae_continue/vae_tabular.py` (`TransformerBlock`).
   - Fusion: the layer structure (attention, normalisation, feed-forward, output projections starting at zero), in `scripts/joint_pipeline/cross_attention.py` (`LatentFusion`).
2. **Numerical safety**: tiny numbers that avoid dividing by zero or overflowing, such as the `1e-8` and `1e-6` in normalisations and ratios (`cross_attention.py`, `train_fusion.py`, both `vae_tabular.py` and `phased_search.py`) and the limits on the width of the Gaussians of the continuous VAE (`scripts/vae_continue/vae_tabular.py`).
3. **The shape of the correlation loss** of both VAEs, in `ssim_correlation_loss*` of both `vae_tabular.py` files: the Gaussian window (up to 7, width 1.5), and a block term (0.1) that is only used when questionnaire groups are given (the pipeline gives none). Its weight and thresholds are config settings.
4. **The shape of the VAE score**: how the latent variance is normalised (`latent_var / (latent_var + 1)`) in `evaluate_model` of both `phased_search.py` files. The weights of the score are config settings.

5. **Diffusion training and sampling** (`scripts/diffusion/train.py`, `scripts/utils/utils_train.py`, `run_diffusion.py`). The config holds the settings you tune (steps, learning rate, noise schedule, layer widths, dropout, guidance, ...); these are fixed in the code:
   - Optimizer AdamW; the learning rate falls linearly to 0 over the steps; gradient norm clipped to 1.0.
   - The weights used for sampling are a moving average of the training weights (rate 0.999, updated every step).
   - Denoiser: an MLP. With a conditioning file it is the conditioned MLP with classifier-free guidance (`mlp_multicond`), without one a plain MLP. The latents are not re-normalised (all transformations are off, `latent_transform_config`).
   - At sampling time the conditioning dropout is switched off (`p_uncond = 0`); the guidance strength is `cfg_scale` from the config.
   - Correlation term of the loss (only when `diffusion.correlation_weight` > 0): predictions clamped to [-6, 6] and a variance penalty divided by 25.
   - Logging every 100 steps, printed every 500. `ema_every` (1000) in `train.py` is never read.
   - The functions `train` and `sample` default to `cuda:1`, but `run_diffusion.py` and the search always give them their own device (`cuda` if available, else `cpu`), so that default is never used.

## Pipeline stages (in order)

The 20 steps of `run_pipeline.py`, in 6 blocks:

1. `build_dataset`: preprocessing (see below)
2. `search_categorical_vae` / `train_categorical_vae` / `check_categorical_vae`: VAE for categorical + ordinal variables (hyperparameter search, several training runs, reconstruction check)
3. `search_continuous_vae` / `train_continuous_vae` / `check_continuous_vae`: the same for continuous variables
4. `copy_latents`, `train_fusion`, `encode_baseline` / `check_baseline`, `encode_with_fusion` / `check_fusion`: the cross-attention fusion of the two latent spaces, and a baseline without fusion, each with a reconstruction check
5. `prepare_conditions`, `search_diffusion`, `run_diffusion`, `decode_synthetic`: conditioning variables, hyperparameter search, training and sampling of the diffusion model, then the synthetic table
6. Evaluation and report:
   - `evaluate_fidelity`: marginal (JSD, Wasserstein), structural (correlation Frobenius norm) and global (MMD, Fréchet distance) fidelity; scores saved in `diffusion/fidelity_scores.json`
   - `evaluate_privacy`: exact matches, distance to the closest record and NNDR against a held-out real baseline, membership-inference attack (`privacy` block of the config); scores saved in `diffusion/privacy_scores.json`
   - `write_report`: `diffusion/report.html`, a self-contained HTML report. It shows the fidelity and privacy scores of the two steps above, its own global scores (accuracy of the binned distributions of single variables, pairs and triples; discriminator AUC; identical rows and distances, each next to a real-vs-real reference), the distribution of every variable (real vs synthetic) and the correlation matrices, with a scatter plot for each pair whose correlation is not preserved (`report` block of the config).

Any step can run alone on an existing experiment folder, e.g. `python -m deepsynth.report.generate --config my_run.config.yaml --experiment experiments/<folder>`.

How the models work (details in the `.md` next to each script folder):

- **Cat/ord VAE** (`scripts/vae_cat`): embeddings + presence mask; loss = cross-entropy + mask BCE + KLD, with a controller adapting beta to keep KLD near `TARGET_KLD`.
- **Continuous VAE** (`scripts/vae_continue`): Gaussian-mixture negative log-likelihood loss.
- **Fusion** (`scripts/joint_pipeline`): cross-attention merges the two latent spaces into one joint latent.
- **Diffusion** (`scripts/diffusion`): tab-DDPM in the joint latent space, conditioned on social variables with classifier-free guidance. No whitening is applied (latents are normalized in `encode_joint_latents.py`).
- **Decoding** (`decode_joint_latents`): synthetic latents go back through both VAE decoders; cat/ord values are sampled (`--sample_cats --sample_ords`, with temperature).

Each VAE is trained several times (one run per seed). Every later stage uses the same run of each VAE: the lowest score among the runs whose beta controller converged, chosen by `scripts/utils/vae_runs.py` and printed in each stage's log. Each run is a different network, so its latents are always decoded with its own checkpoint.

## Data: the pipeline does its own preprocessing

Two input modes (`input.mode`). In both, every CSV has row 1 = column names, row 2 = types (`cat`, `ord`, `continue`, `heure`), then the patients. Columns without a type are ignored. A patient-id column is required (`input.patient_id_prefix` finds it by the start of its name); it must have NO type, because it is not a variable: a typed id stops the run (also reported by the dry run). It is renamed `input.patient_id_name` in `processed/dataset.csv`, so no input column may already have that name. Patient ids and visit keys can be numbers (`1001`, `1001.0`: the same patient) or text (`P0001`, `V2`), in both modes.

- `single`: one merged CSV, one row per patient (`input.csv`).
- `tables`: a folder of per-table CSVs (`input.dir`). One visit is kept per patient using a visit table (`input.visit`: file, column, value, key prefix and key name, e.g. `bp_visites.csv`, `id_visit` = 2; the key name is only the temporary name of the visit column while visits are compared and does not appear in the output), then the tables are inner-joined on the patient id (patients missing from any table are dropped). Tables with no typed column are skipped.

The first stage (`scripts/preprocessing/build_dataset.py`) then:
- drops columns with more than `max_missing` missing values, and cat/ord columns where one value exceeds `max_dominance`;
- continuous: clipped to `clip_percentiles`, then quantile-transformed;
- cat/ord: integer-encoded, missing = -1;
- time (`heure`): sin/cos.

Outputs (in `processed/`): the dataset, a JSON legend (code -> original value), the fitted quantile transformers.

The data is not in the repo: point `input.csv` or `input.dir` to yours. `--dry-run` tells you right away if a conditioning column is missing or untyped.

## Libraries

- Core: `torch` (models), `numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`, `seaborn`, `plotly`, `networkx`, `optuna` (hyperparameter search), `libzero` (seeding), `rtdl`, `category-encoders`, `PyYAML` (run config), `tomli`/`tomli-w` (old TabDDPM configs), `icecream`.
- Baselines / evaluation: `imbalanced-learn` (SMOTE), `catboost`, `skorch`, `xgboost` (optional).
- Pinned but never imported: `dython`, `pyarrow`, `rdt`, `tqdm`.

## Notes

- `SCIENCE_NOTES.md`: open scientific questions (for example, there is no holdout of patients, so privacy cannot be tested the standard way).
- Per-stage docs: `scripts/diffusion/DIFFUSION.md`, `scripts/vae_cat/VAE_CAT.md`, `scripts/vae_continue/VAE_CONT.md`, `scripts/joint_pipeline/JOINT_PIPELINE.md`, `scripts/preprocessing/PREPROCESSING.md` (older multi-file flow), `scripts/diagnostic/DIAGNOSTIC.md`.