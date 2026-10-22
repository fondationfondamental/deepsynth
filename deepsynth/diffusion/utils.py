"""deepsynth/diffusion/utils.py

Intent:
    Shared training/sampling helpers used by `deepsynth/diffusion/train.py` and `deepsynth/diffusion/sample.py`.

Main responsibilities:
    - Constructing the denoiser backbone (`get_model`).
    - Loading `.npy` dataset splits into a `lib.Dataset` and applying transforms (`make_dataset`).
    - Utility helpers like EMA updates.
"""

import numpy as np
import os
import deepsynth.external.tab_ddpm_lib as lib
from deepsynth.diffusion.tab_ddpm.modules import MLPDiffusion, MLPDiffusionMultiCond, ResNetDiffusion


def denoiser_params(hidden_layers: list[int], dropout: float) -> dict:
    """Parameters of the MLP denoiser: one definition for the diffusion search and the final run."""
    return {
        "num_classes": 0,
        "is_y_cond": True,
        "rtdl_params": {"d_layers": list(hidden_layers), "dropout": dropout},
    }


def latent_transform_config(seed: int) -> dict:
    """The (no-op) transformations of the latent dataset: one definition for the search and the final run."""
    return {
        "seed": seed,
        "normalization": None,
        "num_nan_policy": None,
        "cat_nan_policy": None,
        "cat_min_frequency": None,
        "cat_encoding": None,
        "y_policy": "default",
    }


# crée le modèle de diffusion qui va prédire les paramètres du bruit
# reçoit xt et t et renvoie x0 ou bruit
def get_model(
    model_name: str, model_params: dict, n_num_features: int, category_sizes: list
) -> object:
    """Create the denoising network given a name and parameter dict.

    Args:
        model_name: Model identifier (e.g. `mlp`, `resnet`).
        model_params: Keyword args forwarded to the model constructor.
        n_num_features: Number of numeric features.
        category_sizes: Cardinalities of categorical features.

    Returns:
        Instantiated torch model.
    """
    print(model_name)
    if model_name == "mlp":
        model = MLPDiffusion(**model_params)
    elif model_name == "mlp_multicond":
        # Multi-variable conditioning: model_params must contain
        # 'd_in', 'cond_cardinalities', 'rtdl_params' and optionally 'dim_t'.
        # Drop legacy keys that don't apply to MLPDiffusionMultiCond.
        params = {
            k: v
            for k, v in model_params.items()
            if k not in ("num_classes", "is_y_cond")
        }
        model = MLPDiffusionMultiCond(**params)
    elif model_name == "resnet":
        model = ResNetDiffusion(**model_params)
    else:
        raise "Unknown model!"
    return model


def update_ema(target_params: list, source_params: list, rate: float = 0.999):
    """
    Update target parameters to be closer to those of source parameters using
    an exponential moving average.
    :param target_params: the target parameter sequence.
    :param source_params: the source parameter sequence.
    :param rate: the EMA rate (closer to 1 means slower).
    """
    for targ, src in zip(target_params, source_params):
        targ.detach().mul_(rate).add_(src.detach(), alpha=1 - rate)


def concat_y_to_X(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    if X is None:
        return y.reshape(-1, 1)
    return np.concatenate([y.reshape(-1, 1), X], axis=1)


# prend données brutes et les transforme en données utilisables par le modèle
def make_dataset(
    data_path: str,
    T: lib.Transformations,
    num_classes: int,
    is_y_cond: bool,
    change_val: bool,
):
    # classification
    if num_classes > 0:
        X_cat = (
            {}
            if os.path.exists(os.path.join(data_path, "X_cat_train.npy"))
            or not is_y_cond
            else None
        )
        X_num = (
            {} if os.path.exists(os.path.join(data_path, "X_num_train.npy")) else None
        )
        y = {}

        for split in ["train", "val", "test"]:
            X_num_t, X_cat_t, y_t = lib.read_pure_data(data_path, split)
            if X_num is not None:
                X_num[split] = X_num_t
            if not is_y_cond:
                X_cat_t = concat_y_to_X(X_cat_t, y_t)
            if X_cat is not None:
                X_cat[split] = X_cat_t
            y[split] = y_t
    else:
        # regression
        X_cat = (
            {} if os.path.exists(os.path.join(data_path, "X_cat_train.npy")) else None
        )
        X_num = (
            {}
            if os.path.exists(os.path.join(data_path, "X_num_train.npy"))
            or not is_y_cond
            else None
        )
        y = {}

        for split in ["train", "val", "test"]:
            X_num_t, X_cat_t, y_t = lib.read_pure_data(data_path, split)
            if not is_y_cond:
                X_num_t = concat_y_to_X(X_num_t, y_t)
            if X_num is not None:
                X_num[split] = X_num_t
            if X_cat is not None:
                X_cat[split] = X_cat_t
            y[split] = y_t

    info = lib.load_json(os.path.join(data_path, "info.json"))

    # Filter out constant categorical columns (cardinality=1) to prevent NaN in multinomial diffusion
    if X_cat is not None:
        import numpy as np

        train_cat = X_cat["train"]
        cardinalities = [
            len(np.unique(train_cat[:, i])) for i in range(train_cat.shape[1])
        ]
        valid_cols = [i for i, card in enumerate(cardinalities) if card > 1]
        if len(valid_cols) < train_cat.shape[1]:
            print(
                f"[WARNING] Dropping {train_cat.shape[1] - len(valid_cols)} constant categorical columns"
            )
            print(f"  Cardinalities: {cardinalities}")
            if len(valid_cols) == 0:
                print(
                    "[WARNING] No valid categorical columns remain, setting X_cat to None"
                )
                X_cat = None
            else:
                for split in X_cat.keys():
                    X_cat[split] = X_cat[split][:, valid_cols]

    D = lib.Dataset(
        X_num,
        X_cat,
        y,
        y_info={},
        task_type=lib.TaskType(info["task_type"]),
        n_classes=info.get("n_classes"),
    )

    if change_val:
        D = lib.change_val(D)

    return lib.transform_dataset(D, T, None)
