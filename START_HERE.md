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

Nothing is hardcoded; every setting is required:

```bash
bash run_pipeline.sh --run-name lou --input-csv path/to/data.csv --z-dim 64 --target-kld 2.0
```

OR -> put the settings in a file (copy `run.config.example` to `run.config`, which git ignores) and run:

```bash
bash run_pipeline.sh --config run.config      # flags override the file
```

Missing or invalid settings stop the script with an error message. `--help` lists everything. Outputs go to `experiments/<YYYY-MM-DD>_<run-name>/` (a `_2`, `_3`... suffix is added if that folder already exists), logs to `logs/`.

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

Caveat: `copy_latents` and `encode_nocross` hardcode the checkpoint `vae_run3_vae.pth`, so run 3 is always used, not the best run.

## Data: the pipeline does its own preprocessing

You give it **one raw merged CSV** (not preprocessed). The first stage, `prepare_processed` (`scripts/preprocessing/build_dataset_single_csv.py`), builds the processed dataset:

- Input: row 0 = column names, row 1 = types (`cat`, `ord`, `continue`, `heure`), then one row per patient (baseline only). Columns without a type are ignored, except `usubjid` (patient ID).
- Drops columns with >95% missing, and cat/ord columns where one value is >98%.
- Continuous: clipped, then quantile-transformed.
- Cat/ord: integer-encoded, missing = -1.
- Time (`heure`): sin/cos.
- Outputs: processed CSV, a JSON legend (code -> original value), the fitted quantile transformers.

The data is not in the repo. Pass your file with `--input-csv`.

## Libraries

- Core: `torch` (models), `numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`, `seaborn`, `plotly`, `networkx`, `optuna` (hyperparameter search), `libzero` (seeding), `rtdl`, `category-encoders`, `tomli`/`tomli-w` (configs), `icecream`.
- Baselines / evaluation: `imbalanced-learn` (SMOTE), `catboost`, `skorch`, `xgboost` (optional).
- Pinned but never imported: `dython`, `pyarrow`, `rdt`, `tqdm`.
- **Not installed:** `mostlyai-qa`. Only `scripts/analysis/rapport_mostlyai.py` needs it, and it would upgrade `torch` and break the rest. The HTML report in `generate_report.py` does not need it.

## Notes

- Per-stage docs: `scripts/diffusion/DIFFUSION.md`, `scripts/vae_cat/VAE_CAT.md`, `scripts/vae_continue/VAE_CONT.md`, `scripts/joint_pipeline/JOINT_PIPELINE.md`, `scripts/preprocessing/PREPROCESSING.md` (older multi-file flow), `scripts/diagnostic/DIAGNOSTIC.md`.
- `CONFIG_DESCRIPTION.md` documents the old TabDDPM `.toml` configs (legacy flow).
