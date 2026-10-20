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

## Run

```bash
python run_pipeline.py --config my_run.config.yaml
```

Copy `run.config.example.yaml` to `my_run.config.yaml` (git ignores `*.config.yaml`) and fill it in. It is a YAML file with sections (`run`, `input`, `preprocessing`, `conditioning`, `vae`, `fusion`, `diffusion`, `decoding`). **Every key is required** (no defaults), so the config is a complete record of the run. `vae.categorical_search` and `vae.continuous_search` list the candidate values each VAE's grid search tries (several values = searched, one value = fixed). `vae.categorical_fallback` and `vae.continuous_fallback` give one value per setting, used only if its search phase is skipped and, in phase 1, for the settings no phase has chosen yet. `vae.categorical_training` and `vae.continuous_training` hold the fixed training settings of each VAE (learning rate, patience, number of runs, seed, ...), used by its search and its final training. `vae.categorical_score` and `vae.continuous_score` hold the weights of the score that grades a trained VAE: it decides the search winner and which final run the later stages use.

- Override a value: `--set fusion.epochs=100`
- Check without running: `--dry-run` executes nothing and verifies: the config (every key present and valid), the input files (names row, type row, patient id, visit table, conditioning columns), the 14 stage scripts (they exist, every argument the pipeline gives them exists, every required argument is given), and which arguments a script would fill with a default path because the pipeline does not give them (a hidden dependency on files outside the run). It then shows the 18 stages with what each does. Errors stop a real run too; add `--commands` to also print the full command of every stage.

Everything one run produces lives in `experiments/<YYYY-MM-DD>_<run-name>/` (a `_2`, `_3`... suffix is added if it exists): `config.yaml` (the settings used), `logs/`, `processed/`, and one folder per stage.

The runner code is in `scripts/pipeline/` (`config.py`, `preflight.py`, `stages.py`, `runner.py`).

## Pipeline stages (in order)

1. `prepare_processed`: preprocessing (see below)
2. `vae_cat_search` / `vae_cat_train` / `vae_cat_decode`: VAE for categorical + ordinal variables (hyperparameter search, 3 training runs, reconstruction check)
3. `vae_continue_search` / `_train` / `_decode`: same for continuous variables
4. `copy_latents`: extract the latents of both VAEs
5. `train_fusion`: train the cross-attention layer that merges the two latent spaces
6. `encode_nocross` / `reconstruct_nocross`: baseline without cross-attention
7. `encode_joint_latents` / `reconstruct_joint_latents`: joint latents with fusion, and reconstruction check
8. `prepare_conditions`: conditioning variables for the diffusion model
9. `diffusion_search` / `diffusion_run`: hyperparameter search, then train and sample the diffusion model
10. `decode_joint_latents`: decode synthetic latents into the final CSV
11. `evaluate_synthetic`: fidelity evaluation of the synthetic data

How the models work (details in the `.md` next to each script folder):

- **Cat/ord VAE** (`scripts/vae_cat`): embeddings + presence mask; loss = cross-entropy + mask BCE + KLD, with a controller adapting beta to keep KLD near `TARGET_KLD`.
- **Continuous VAE** (`scripts/vae_continue`): Gaussian-mixture negative log-likelihood loss.
- **Fusion** (`scripts/joint_pipeline`): cross-attention merges the two latent spaces into one joint latent.
- **Diffusion** (`scripts/diffusion`): tab-DDPM in the joint latent space, conditioned on social variables with classifier-free guidance. No whitening is applied (latents are normalized in `encode_joint_latents.py`).
- **Decoding** (`decode_joint_latents`): synthetic latents go back through both VAE decoders; cat/ord values are sampled (`--sample_cats --sample_ords`, with temperature).

Each VAE is trained several times (one run per seed). Every later stage uses the same run of each VAE: the lowest score among the runs whose beta controller converged, chosen by `scripts/utils/vae_runs.py` and printed in each stage's log. Each run is a different network, so its latents are always decoded with its own checkpoint.

## Data: the pipeline does its own preprocessing

Two input modes (`input.mode`). In both, every CSV has row 1 = column names, row 2 = types (`cat`, `ord`, `continue`, `heure`), then the patients. Columns without a type are ignored; a patient-id column is required.

- `single`: one merged CSV, one row per patient (`input.csv`).
- `tables`: a folder of per-table CSVs (`input.dir`). One visit is kept per patient using a visit table (`input.visit`: file, column, value, key prefix, e.g. `bp_visites.csv`, `id_visit` = 2), then the tables are inner-joined on the patient id (patients missing from any table are dropped). Tables with no typed column are skipped.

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
- **Not installed:** `mostlyai-qa`. Only `scripts/analysis/rapport_mostlyai.py` needs it, and it would upgrade `torch` and break the rest. The HTML report in `generate_report.py` does not need it.

## Notes

- Per-stage docs: `scripts/diffusion/DIFFUSION.md`, `scripts/vae_cat/VAE_CAT.md`, `scripts/vae_continue/VAE_CONT.md`, `scripts/joint_pipeline/JOINT_PIPELINE.md`, `scripts/preprocessing/PREPROCESSING.md` (older multi-file flow), `scripts/diagnostic/DIAGNOSTIC.md`.
- `CONFIG_DESCRIPTION.md` documents the old TabDDPM `.toml` configs (legacy flow).
