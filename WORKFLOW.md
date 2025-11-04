# Tab-DDPM Latent-Space Workflow (Step-by-Step)

This document summarizes the end-to-end workflow and the scripts we added/used. Follow in order.

## 0) Environment
- Activate and set path:
  - `source .venv/bin/activate`
  - `export PYTHONPATH=./`

## 1) Clean raw CSV
- Script: `scripts/clean_csv.py`
- Purpose: Clean a raw CSV (drop sparse rows, impute/fill missing, optionally drop constant or ID-like columns, clip outliers).
- Common examples:
  - Basic clean:
    - `python scripts/clean_csv.py --csv data/raw.csv --out data/clean.csv`
  - With extra options:
    - `python scripts/clean_csv.py \
      --csv data/raw.csv \
      --out data/clean.csv \
      --row-thresh 0.7 \
      --drop-id-cols \
      --drop-constant-cols \
      --clip-low 0.001 \
      --clip-high 0.999 \
      --drop-cols "id_col1,id_col2"`

## 2) Convert cleaned CSV to processed NumPy dataset
- Script: `scripts/prepare_csv.py`
- Purpose: Split cleaned CSV into train/val/test and write `.npy` files and `info.json`.
- Outputs in `<processed_dir>`:
  - `X_num_{train,val,test}.npy` (if numeric cols exist)
  - `X_cat_{train,val,test}.npy` (if categorical cols exist)
  - `y_{train,val,test}.npy`
  - `info.json` with `task_type`, `n_classes` (if classification), sizes and feature counts
- Optional helpers to list columns from CSV:
  - List categorical columns by dtype and save to file:
    - `python scripts/list_categoricals.py --csv data/clean.csv --out _data/cats.txt`
  - List numerical columns by dtype and save to file:
    - `python scripts/list_numericals.py --csv data/clean.csv --out _data/nums.txt`
- Examples:
  - Regression, infer categorical columns by dtype:
    - `python scripts/prepare_csv.py --csv data/clean.csv --target target_col --out-dir _data/mydataset/processed --val-size 0.1 --test-size 0.2 --seed 42`
  - Provide categorical columns explicitly:
    - `python scripts/prepare_csv.py --csv data/clean.csv --target target_col --cat-features "sex,city,job" --out-dir _data/mydataset/processed`
  - Provide categoricals via file:
    - `python scripts/prepare_csv.py --csv data/clean.csv --target target_col --cat-features-file data/cats.txt --out-dir _data/mydataset/processed`
  - Classification override (stratified splits):
    - `python scripts/prepare_csv.py --csv data/clean.csv --target target_col --task-type binclass --out-dir _data/mydataset/processed`
  - Unconditional (creates dummy target):
    - `python scripts/prepare_csv.py --csv data/clean.csv --unconditional --dummy-value 0.0 --out-dir _data/mydataset/processed`

## 3) Train VAE and write latent dataset + config
- Script: `scripts/prepare_latents.py`
- Purpose: Train a VAE on the processed dataset (train split), encode all splits into latents `Z`, and optionally emit a DDPM config for the latent dataset.
- Command:
  - `python scripts/prepare_latents.py \
    --real_data_path _data/mydataset/processed \
    --output_dir _data/mydataset/latents \
    --z_dim 64 \
    --epochs 50 \
    --batch_size 256 \
    --device cpu \
    --update_config_out exp/ff_bp_small-29-10-2025/config.latents.toml`
- Outputs:
  - Latents folder: `X_num_{train,val,test}.npy` (Z vectors), `y_*.npy`, `info.json`
  - VAE weights: `exp/vae_latents_vae.pth`
  - Updated config pointing to latents: `exp/ff_bp_small-29-10-2025/config.latents.toml`

## 4) Edit the latents config (important)
- File: `exp/ff_bp_small-29-10-2025/config.latents.toml`
- Set:
  - Top-level:
    - `parent_dir = "exp/latents_exp"`            # fresh run dir
    - `real_data_path = "_data/mydataset/latents"`
    - `num_numerical_features = 64`                # = `--z_dim`
  - `[model_params]`:
    - `num_classes = 0`                            # regression (change for classification)
    - `is_y_cond = true`                           # recommended for meaningful regression
  - `[train.T]` (for latents):
    - `normalization = "__none__"`
    - `num_nan_policy = "__none__"`
    - `cat_nan_policy = "__none__"`
    - `cat_min_frequency = "__none__"`
    - `cat_encoding = "__none__"`
    - `y_policy = "__none__"`
  - `[sample]`:
    - `num_samples = 5000`
    - `batch_size = 512`
  - `[eval.type]`:
    - `eval_model = "simple"`
    - `eval_type = "merged"`                      # recommended over "synthetic"
  - `[eval.T]`:
    - `normalization = "minmax"`
    - `cat_encoding = "__none__"`
    - `y_policy = "default"`                      # needed for regression metrics (std)

## 5) Train DDPM on latents
- Script: `scripts/pipeline.py`
- Command:
  - `python scripts/pipeline.py --config exp/ff_bp_small-29-10-2025/config.latents.toml --train`
- Artifacts saved to `parent_dir` (e.g., `model.pt`, logs).

## 6) Sample synthetic latents
- Script: `scripts/pipeline.py`
- Command:
  - `python scripts/pipeline.py --config exp/ff_bp_small-29-10-2025/config.latents.toml --sample`
- Outputs in `parent_dir`: `X_num_train.npy` (synthetic Z), `y_train.npy`.

## 7) Evaluate
- Script: `scripts/pipeline.py`
- Command:
  - `python scripts/pipeline.py --config exp/ff_bp_small-29-10-2025/config.latents.toml --eval`
- Prints metrics (r2/rmse for regression). With `eval_type="merged"`, trains on real+synthetic and evaluates on real splits.

## Notes & Tips
- Latents contain only numerical features (Z). Keep all `[train.T]` categorical settings as `"__none__"` for latents.
- Use `is_y_cond = true` for regression to avoid trivial synthetic targets.
- If you change major settings, set a fresh `parent_dir` to avoid mixing outputs.
- To decode synthetic latents back to original feature space, load `exp/vae_latents_vae.pth` and run the VAE decoder on sampled `Z` (optional, separate script can be added).
