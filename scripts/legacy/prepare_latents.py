"""scripts/prepare_latents.py

Intent:
    Train a simple tabular VAE on the prepared dataset (train split) and encode
    all splits into a latent numeric representation. This is useful when you want
    to run TabDDPM on learned continuous latents instead of raw mixed-type features.

Inputs:
    - Either `--config` (reads `real_data_path` from the config) or `--real_data_path`.
    - A prepared dataset folder containing `X_num_*.npy`, `X_cat_*.npy` (optional),
      and `y_*.npy`.

Outputs:
    - A new folder (default: sibling `latents/`) containing:
        - `X_num_{split}.npy` latents (size `z_dim`)
        - copied `y_{split}.npy`
        - copied `info.json`
    - Optionally writes an updated config pointing to the latent dataset.
"""

# ---------------------------------------------------------------------------
# NOTE: THIS SCRIPT DOES NOT WORK ANY MORE. It is kept for reference only.
#
# It was written for an older, single `scripts/vae_tabular.py`. Since then:
#   1. That module no longer exists. It was split into
#        scripts/vae_cat/vae_tabular.py       (categorical and ordinal columns)
#        scripts/vae_continue/vae_tabular.py  (continuous columns)
#      so the import `from scripts.vae_tabular import ...` below fails.
#   2. train_vae() no longer has default values: its arguments are keyword-only and ALL
#      required, because every training value now comes from the run config
#      (blocks vae.continuous_training and vae.continuous_search of run.config.example.yaml).
#
# To make it work again (this script encodes numeric latents, i.e. the continuous VAE):
#   - import from scripts.vae_continue.vae_tabular instead of scripts.vae_tabular;
#   - drop X_cat / cat_cardinalities from the call (the continuous VAE has no categorical
#     inputs; for categorical columns use scripts/vae_cat/vae_tabular.py instead);
#   - give every argument of scripts.vae_continue.vae_tabular.train_vae, for example
#       train_vae(X_num=..., out_prefix=..., batch_size=..., epochs=..., z_dim=..., hidden_dim=...,
#                 val_ratio=..., patience=..., beta_init=..., beta_min=..., beta_max=...,
#                 target_kld=..., Kp=..., Ki=..., corr_ssim_weight=..., n_gmm_components=...,
#                 learning_rate=..., weight_decay=..., grad_clip=..., mask_weight=...,
#                 ssim_mask_threshold=..., ssim_alpha=..., ssim_min_batch=...,
#                 mean_anchor_weight=..., gumbel_tau=...)
#     (typical values: run.config.example.yaml, vae.continuous_search / vae.continuous_training);
#   - train_vae returns a tuple, so use  model = train_vae(...)[0];
#   - encode_dataset_and_save(model, X_num, X_cat, X_ord, out_file, device, ...) is the
#     current signature: pass the arrays by keyword, and no `X_cat` for the continuous VAE.
#
# Simplest way to get the same result today: run the pipeline (python run_pipeline.py
# --config ...), whose stage "vae_continue_train" calls scripts/vae_continue/run_training.py.
# ---------------------------------------------------------------------------

import argparse
import os
import shutil
import numpy as np
import torch
import lib

from scripts.vae_tabular import train_vae, encode_dataset_and_save


def _maybe(path: str) -> np.ndarray | None:
    """Load a `.npy` file if it exists, otherwise return None."""
    return np.load(path, allow_pickle=True) if os.path.exists(path) else None


def _load_split(dir_path: str, split: str) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Load (X_num, X_cat, y) arrays for a split from a prepared dataset folder."""
    X_num = _maybe(os.path.join(dir_path, f"X_num_{split}.npy"))
    X_cat = _maybe(os.path.join(dir_path, f"X_cat_{split}.npy"))
    y = _maybe(os.path.join(dir_path, f"y_{split}.npy"))
    return X_num, X_cat, y


def main():
    """Train a VAE and write latent `X_num_*.npy` splits to an output directory."""
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=str, default=None)
    p.add_argument('--real_data_path', type=str, default=None)
    p.add_argument('--output_dir', type=str, default=None)
    p.add_argument('--z_dim', type=int, default=64)
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--device', type=str, default=('cuda' if torch.cuda.is_available() else 'cpu'))
    p.add_argument('--update_config_out', type=str, default=None)
    p.add_argument('--vae_prefix', type=str, default='exp/vae_latents')
    args = p.parse_args()

    if args.config is not None:
        cfg = lib.load_config(args.config)
        real_data_path = args.real_data_path or cfg['real_data_path']
    else:
        assert args.real_data_path is not None, 'Provide --real_data_path or --config'
        real_data_path = args.real_data_path

    real_data_path = os.path.normpath(real_data_path)
    output_dir = args.output_dir or os.path.join(os.path.dirname(real_data_path), 'latents')
    os.makedirs(output_dir, exist_ok=True)

    # Load splits
    X_num_train, X_cat_train, y_train = _load_split(real_data_path, 'train')
    assert y_train is not None, 'y_train.npy is required in real_data_path'

    # Load other splits early (for unseen-category handling)
    X_num_val, X_cat_val, y_val = _load_split(real_data_path, 'val')
    X_num_test, X_cat_test, y_test = _load_split(real_data_path, 'test')

    # If categorical arrays are strings, encode them to integer codes per column
    def _is_numeric_int(arr):
        return arr.dtype.kind in ('i', 'u')

    mappings = None
    add_unknown_flags = None
    if X_cat_train is not None and not _is_numeric_int(X_cat_train):
        # Fit mappings on TRAIN only
        # This prevents leaking information from val/test into the encoder.
        n_cat_cols = X_cat_train.shape[1]
        mappings = []
        add_unknown_flags = []
        for i in range(n_cat_cols):
            uniques_train = np.unique(X_cat_train[:, i])
            mapping = {v: idx for idx, v in enumerate(uniques_train)}
            # Check unseen in val/test
            add_unknown = False
            for Xc in [X_cat_val, X_cat_test]:
                if Xc is None:
                    continue
                unseen_mask = ~np.isin(Xc[:, i], uniques_train)
                if unseen_mask.any():
                    add_unknown = True
                    break
            mappings.append(mapping)
            add_unknown_flags.append(add_unknown)

        def transform(Xc):
            if Xc is None:
                return None
            Xc_enc = np.empty_like(Xc, dtype=np.int64)
            for i in range(Xc.shape[1]):
                mapping = mappings[i]
                add_unknown = add_unknown_flags[i]
                unknown_index = len(mapping) if add_unknown else None
                col = Xc[:, i]
                enc_col = np.empty(col.shape[0], dtype=np.int64)
                for j, v in enumerate(col):
                    if v in mapping:
                        enc_col[j] = mapping[v]
                    else:
                        enc_col[j] = unknown_index if unknown_index is not None else 0
                Xc_enc[:, i] = enc_col
            return Xc_enc

        X_cat_train = transform(X_cat_train)
        X_cat_val = transform(X_cat_val)
        X_cat_test = transform(X_cat_test)

    # Cat cardinalities (after potential encoding). If still None, there are no cats.
    if X_cat_train is not None:
        if mappings is not None and add_unknown_flags is not None:
            # Use mapping sizes + unknown bucket if added
            cat_cardinalities = [ (len(mappings[i]) + (1 if add_unknown_flags[i] else 0)) for i in range(len(mappings)) ]
        else:
            cat_cardinalities = [int(X_cat_train[:, i].max()) + 1 for i in range(X_cat_train.shape[1])]
    else:
        cat_cardinalities = []

    # Sanitize numeric arrays: replace NaN/Inf with zeros
    def _sanitize_num(X):
        if X is None:
            return None
        X = X.astype(np.float32, copy=False)
        mask = ~np.isfinite(X)
        if mask.any():
            X[mask] = 0.0
        return X

    X_num_train = _sanitize_num(X_num_train)
    X_num_val = _sanitize_num(X_num_val)
    X_num_test = _sanitize_num(X_num_test)

    # Train VAE
    model = train_vae(
        X_num=X_num_train,
        X_cat=X_cat_train,
        cat_cardinalities=cat_cardinalities,
        out_prefix=args.vae_prefix,
        batch_size=args.batch_size,
        epochs=args.epochs,
        z_dim=args.z_dim,
        device=args.device,
    )

    # Encode splits
    for split in ['train', 'val', 'test']:
        # Use already loaded/encoded arrays
        if split == 'train':
            X_num_s, X_cat_s, y_s = X_num_train, X_cat_train, y_train
        elif split == 'val':
            X_num_s, X_cat_s, y_s = X_num_val, X_cat_val, y_val
        else:
            X_num_s, X_cat_s, y_s = X_num_test, X_cat_test, y_test
        if (X_num_s is not None) or (X_cat_s is not None):
            out_file = os.path.join(output_dir, f"X_num_{split}.npy")
            encode_dataset_and_save(model, X_num_s if X_num_s is not None else np.zeros((y_s.shape[0], 0), dtype=np.float32), X_cat_s, out_file=out_file, device=args.device)
        if y_s is not None:
            shutil.copyfile(os.path.join(real_data_path, f"y_{split}.npy"), os.path.join(output_dir, f"y_{split}.npy"))

    # Copy info.json
    info_src = os.path.join(real_data_path, 'info.json')
    if os.path.exists(info_src):
        shutil.copyfile(info_src, os.path.join(output_dir, 'info.json'))

    # Optionally write updated config
    if args.update_config_out is not None:
        if args.config is not None:
            base = lib.load_config(args.config)
        else:
            base = {
                'seed': 0,
                'parent_dir': 'exp/latents_exp',
                'real_data_path': None,
                'model_type': 'mlp',
                'device': 'cpu',
                'num_numerical_features': None,
                'model_params': {
                    'num_classes': 0,
                    'is_y_cond': False,
                    'rtdl_params': {'d_layers': [256, 256], 'dropout': 0.0},
                },
                'diffusion_params': {
                    'num_timesteps': 1000,
                    'gaussian_loss_type': 'mse',
                    'scheduler': 'cosine',
                },
                'train': {
                    'main': {'steps': 30000, 'lr': 2e-4, 'weight_decay': 1e-5, 'batch_size': 1024},
                    'T': {
                        'seed': 0,
                        'normalization': None,
                        'num_nan_policy': None,
                        'cat_nan_policy': None,
                        'cat_min_frequency': 0.05,
                        'cat_encoding': None,
                        'y_policy': None,
                    },
                },
                'sample': {'num_samples': 5000, 'batch_size': 512, 'seed': 0},
                'eval': {'type': {'eval_model': 'simple', 'eval_type': 'synthetic'}, 'T': {'seed': 0, 'normalization': 'minmax', 'cat_encoding': None, 'y_policy': None}},
            }
        base['real_data_path'] = output_dir
        base['num_numerical_features'] = args.z_dim
        # Avoid quantile normalization on latents
        if 'train' in base and 'T' in base['train']:
            base['train']['T']['normalization'] = None
            base['train']['T']['cat_encoding'] = None
        lib.dump_config(base, args.update_config_out)
        print(f"Wrote updated config to {args.update_config_out}")

    print("Prepared VAE latents at:", output_dir)
    print("Next: run your pipeline --train with the updated config pointing to this folder.")


if __name__ == '__main__':
    main()
