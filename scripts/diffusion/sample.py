"""scripts/sample.py

Intent:
    Generate synthetic samples from a trained TabDDPM diffusion model and write
    them to `parent_dir` as `.npy` artifacts.

Notes:
    - Typically invoked via `scripts/pipeline.py --sample`.
    - Writes `X_num_train.npy`, `X_cat_train.npy` (optional), and `y_train.npy` under
      `parent_dir` for downstream evaluation scripts.
"""

import torch
import numpy as np
import zero
import os
from tab_ddpm.gaussian_multinomial_diffsuion import GaussianMultinomialDiffusion
from scripts.utils.utils_train import get_model, make_dataset
from lib import round_columns
import lib


# converti proba en catégorie
# valeur avec la + grande proba devient 1 et les autres deviennent 0
def to_good_ohe(ohe, X: np.ndarray) -> np.ndarray:
    """Convert soft one-hot outputs into a hard one-hot representation.

    Args:
        ohe: Fitted OneHotEncoder-like object with `_n_features_outs`.
        X: Array with concatenated one-hot blocks.

    Returns:
        A hard one-hot array with the same shape as `X`.
    """
    indices = np.cumsum([0] + ohe._n_features_outs)
    Xres = []
    for i in range(1, len(indices)):
        x_ = np.max(X[:, indices[i - 1] : indices[i]], axis=1)
        t = X[:, indices[i - 1] : indices[i]] - x_.reshape(-1, 1)
        Xres.append(np.where(t >= 0, 1, 0))
    return np.hstack(Xres)


def sample(
    parent_dir,
    real_data_path="data/higgs-small",
    batch_size=2000,
    num_samples=0,
    model_type="mlp",
    model_params=None,
    model_path=None,
    num_timesteps=1000,
    gaussian_loss_type="mse",
    scheduler="cosine",
    T_dict=None,
    num_numerical_features=0,
    disbalance=None,
    clip_low: float = -6.0,
    clip_high: float = 6.0,
    device=torch.device("cuda:1"),
    seed=0,
    change_val=False,
) -> None:
    """Sample synthetic rows and persist them under `parent_dir`.

    Args:
        parent_dir: Directory with the trained checkpoint and the output location.
        real_data_path: Prepared dataset folder used for transformations.
        batch_size: Sampling batch size.
        num_samples: Number of rows to sample.
        model_type: Backbone name.
        model_params: Backbone params dict.
        model_path: Path to model checkpoint (`model.pt`).
        num_timesteps: Diffusion timesteps.
        gaussian_loss_type: Loss type used in diffusion.
        scheduler: Noise scheduler.
        T_dict: Transformation dict.
        num_numerical_features: Used for bookkeeping during inverse transforms.
        disbalance: Optional class-balancing strategy.
        device: Torch device.
        seed: Random seed.
        change_val: Whether to use changed validation split.

    Returns:
        None.
    """
    zero.improve_reproducibility(seed)

    T = lib.Transformations(**T_dict)
    D = make_dataset(
        real_data_path,
        T,
        num_classes=model_params["num_classes"],
        is_y_cond=model_params["is_y_cond"],
        change_val=change_val,
    )

    K = np.array(D.get_category_sizes("train"))
    if len(K) == 0 or T_dict["cat_encoding"] == "one-hot":
        # For one-hot encoding, categorical size bookkeeping is handled differently.
        K = np.array([0])

    num_numerical_features_ = D.X_num["train"].shape[1] if D.X_num is not None else 0
    d_in = np.sum(K) + num_numerical_features_
    model_params["d_in"] = int(d_in)
    model = get_model(
        model_type,
        model_params,
        num_numerical_features_,
        category_sizes=D.get_category_sizes("train"),
    )

    model.load_state_dict(torch.load(model_path, map_location="cpu"))

    diffusion = GaussianMultinomialDiffusion(
        K,
        num_numerical_features=num_numerical_features_,
        denoise_fn=model,
        num_timesteps=num_timesteps,
        gaussian_loss_type=gaussian_loss_type,
        scheduler=scheduler,
        device=device,
    )

    diffusion.to(device)
    diffusion.eval()

    _, empirical_class_dist = torch.unique(
        torch.from_numpy(D.y["train"]), return_counts=True
    )
    if empirical_class_dist.numel() == 0:
        empirical_class_dist = torch.tensor([1.0])
    else:
        empirical_class_dist = empirical_class_dist.float()
        if (
            not torch.isfinite(empirical_class_dist).all()
            or empirical_class_dist.sum() <= 0
        ):
            empirical_class_dist = torch.tensor([1.0])
    # empirical_class_dist = empirical_class_dist.float() + torch.tensor([-5000., 10000.]).float()
    if disbalance == "fix":
        # Swap class proportions (binary-only) to test robustness.
        empirical_class_dist[0], empirical_class_dist[1] = (
            empirical_class_dist[1],
            empirical_class_dist[0],
        )
        x_gen, y_gen = diffusion.sample_all(
            num_samples, batch_size, empirical_class_dist.float(), ddim=False
        )

    elif disbalance == "fill":
        # Oversample minority classes to match majority class count.
        ix_major = empirical_class_dist.argmax().item()
        val_major = empirical_class_dist[ix_major].item()
        x_gen, y_gen = [], []
        for i in range(empirical_class_dist.shape[0]):
            if i == ix_major:
                continue
            distrib = torch.zeros_like(empirical_class_dist)
            distrib[i] = 1
            num_samples = val_major - empirical_class_dist[i].item()
            x_temp, y_temp = diffusion.sample_all(
                num_samples, batch_size, distrib.float(), ddim=False
            )
            x_gen.append(x_temp)
            y_gen.append(y_temp)

        x_gen = torch.cat(x_gen, dim=0)
        y_gen = torch.cat(y_gen, dim=0)

    else:
        x_gen, y_gen = diffusion.sample_all(
            num_samples, batch_size, empirical_class_dist.float(), ddim=False
        )

    # try:
    # except FoundNANsError as ex:
    #     print("Found NaNs during sampling!")
    #     loader = lib.prepare_fast_dataloader(D, 'train', 8)
    #     x_gen = next(loader)[0]
    #     y_gen = torch.multinomial(
    #         empirical_class_dist.float(),
    #         num_samples=8,
    #         replacement=True
    #     )
    X_gen, y_gen = x_gen.numpy(), y_gen.numpy()

    # Inverse whitening: z = Σ^{+1/2} z' to restore to VAE latent space
    sigma_sqrt_path = os.path.join(parent_dir, "sigma_sqrt.npy")
    if os.path.exists(sigma_sqrt_path):
        sigma_sqrt = np.load(sigma_sqrt_path)
        X_gen = X_gen @ sigma_sqrt.T
        print(f"[INFO] Inverse whitening applied from {sigma_sqrt_path}")
    else:
        print("[WARN] sigma_sqrt.npy not found — skipping inverse whitening")

    X_gen = np.clip(X_gen, clip_low, clip_high)

    # Apply Cholesky transformation to impose target correlation structure
    target_corr_path = os.path.join(parent_dir, "target_corr.npy")
    if os.path.exists(target_corr_path):
        print(f"[INFO] Applying Cholesky transformation to preserve correlations...")
        target_corr = np.load(target_corr_path)

        # Compute current correlation matrix
        X_centered = X_gen - X_gen.mean(axis=0, keepdims=True)
        X_std = X_gen.std(axis=0, keepdims=True) + 1e-8
        X_normalized = X_centered / X_std
        current_corr = np.corrcoef(X_normalized, rowvar=False)

        # Compute Cholesky decompositions
        try:
            L_target = np.linalg.cholesky(
                target_corr + 1e-6 * np.eye(target_corr.shape[0])
            )
            L_current = np.linalg.cholesky(
                current_corr + 1e-6 * np.eye(current_corr.shape[0])
            )

            # Transform: X_new = X_normalized @ L_current^-1 @ L_target
            L_current_inv = np.linalg.inv(L_current)
            transform_matrix = L_current_inv @ L_target
            X_transformed = X_normalized @ transform_matrix.T

            # Denormalize back
            X_gen = X_transformed * X_std + X_gen.mean(axis=0, keepdims=True)

            # Verify correlation preservation
            final_corr = np.corrcoef(X_gen, rowvar=False)
            corr_diff = np.abs(final_corr - target_corr).mean()
            print(f"[INFO] Correlation preservation - Mean diff: {corr_diff:.6f}")
        except np.linalg.LinAlgError:
            print(
                "[WARN] Cholesky decomposition failed - correlation matrix not positive definite"
            )
    else:
        print(
            f"[INFO] No target correlation matrix found at {target_corr_path}, skipping correlation preservation"
        )

    stats_path = os.path.join(parent_dir, "latent_stats.npz")

    # Check if we have hybrid latent+continuous data
    n_continuous = 0
    if os.path.exists(stats_path):
        stats = np.load(stats_path)
        n_continuous = int(stats.get("n_continuous", 0))

        # Separate denormalization for latents and continuous variables
        if n_continuous > 0:
            mean_latent = stats.get("mean_latent")
            std_latent = stats.get("std_latent")
            mean_cont = stats.get("mean_cont")
            std_cont = stats.get("std_cont")

            n_latent = X_gen.shape[1] - n_continuous
            X_latent = X_gen[:, :n_latent]
            X_continuous = X_gen[:, n_latent:]

            # Denormalize latents
            if mean_latent is not None and std_latent is not None:
                X_latent = X_latent * std_latent + mean_latent

            # Denormalize continuous variables
            if mean_cont is not None and std_cont is not None:
                X_continuous = X_continuous * std_cont + mean_cont

            # Recombine
            X_gen = np.concatenate([X_latent, X_continuous], axis=1)
            print(
                f"[INFO] Separated and denormalized: {n_latent} latent dims + {n_continuous} continuous vars"
            )
        else:
            # Legacy path: no continuous variables
            mean = stats.get("mean_latent", stats.get("mean"))
            std = stats.get("std_latent", stats.get("std"))
            if mean is not None and std is not None:
                if mean.shape[1] == X_gen.shape[1]:
                    X_gen = X_gen * std + mean
                elif mean.shape[1] == X_gen.shape[1] - 1:
                    X_gen = X_gen.copy()
                    X_gen[:, 1:] = X_gen[:, 1:] * std + mean
                else:
                    print(
                        f"[WARNING] latent_stats shape {mean.shape} does not match sampled latents {X_gen.shape}; skipping denorm."
                    )
    else:
        print(
            "[WARNING] latent_stats.npz not found; keeping normalized latents after clipping."
        )

    # Save the final generated latents for decode_latents_diffusion.py
    # This is after inverse whitening and denormalization
    np.save(os.path.join(parent_dir, "X_num_train.npy"), X_gen)
    print(f"[INFO] Saved {X_gen.shape[0]} final generated latents to X_num_train.npy")

    ###
    # X_num_unnorm = X_gen[:, :num_numerical_features]
    # lo = np.percentile(X_num_unnorm, 2.5, axis=0)
    # hi = np.percentile(X_num_unnorm, 97.5, axis=0)
    # idx = (lo < X_num_unnorm) & (hi > X_num_unnorm)
    # X_gen = X_gen[np.all(idx, axis=1)]
    # y_gen = y_gen[np.all(idx, axis=1)]
    ###

    num_numerical_features = int(num_numerical_features_)

    X_num_ = X_gen
    if num_numerical_features < X_gen.shape[1]:
        # Inverse categorical transform back to original category tokens.
        np.save(
            os.path.join(parent_dir, "X_cat_unnorm"), X_gen[:, num_numerical_features:]
        )
        # _, _, cat_encoder = lib.cat_encode({'train': X_cat_real}, T_dict['cat_encoding'], y_real, T_dict['seed'], True)
        if D.cat_transform is not None:
            if T_dict["cat_encoding"] == "one-hot":
                X_gen[:, num_numerical_features:] = to_good_ohe(
                    D.cat_transform.steps[0][1], X_num_[:, num_numerical_features:]
                )
            X_cat = D.cat_transform.inverse_transform(X_gen[:, num_numerical_features:])
        else:
            X_cat = X_gen[:, num_numerical_features:]

    if num_numerical_features_ != 0:
        # Inverse numeric normalization back to the original feature scale.
        # _, normalize = lib.normalize({'train' : X_num_real}, T_dict['normalization'], T_dict['seed'], True)
        print(
            f"[DEBUG] Before inverse: X_gen[:, :num_numerical_features] shape = {X_gen[:, :num_numerical_features].shape}"
        )
        print(
            f"[DEBUG] num_numerical_features = {num_numerical_features}, num_numerical_features_ = {num_numerical_features_}"
        )
        print(
            f"[DEBUG] X_gen normalized stats: min={X_gen[:, :num_numerical_features].min():.4f}, max={X_gen[:, :num_numerical_features].max():.4f}, mean={X_gen[:, :num_numerical_features].mean():.4f}"
        )
        print(f"[DEBUG] Scaler type: {type(D.num_transform)}")
        if hasattr(D.num_transform, "mean_"):
            print(
                f"[DEBUG] Scaler mean shape: {D.num_transform.mean_.shape}, first 3 values: {D.num_transform.mean_[:3]}"
            )
            print(
                f"[DEBUG] Scaler scale shape: {D.num_transform.scale_.shape}, first 3 values: {D.num_transform.scale_[:3]}"
            )
        np.save(
            os.path.join(parent_dir, "X_num_unnorm"), X_gen[:, :num_numerical_features]
        )
        if D.num_transform is not None:
            X_num_ = D.num_transform.inverse_transform(
                X_gen[:, :num_numerical_features]
            )
            print(f"[DEBUG] After inverse: X_num_ shape = {X_num_.shape}")
            print(
                f"[DEBUG] X_num_ stats: min={X_num_.min():.2f}, max={X_num_.max():.2f}, mean={X_num_.mean():.2f}"
            )
        else:
            print(
                "[DEBUG] No numeric normalizer present; skipping inverse_transform and using generated values as-is."
            )
            X_num_ = X_gen[:, :num_numerical_features]
        X_num = X_num_[:, :num_numerical_features]

        X_num_real = np.load(
            os.path.join(real_data_path, "X_num_train.npy"), allow_pickle=True
        )
        print(
            f"[DEBUG] X_num_real shape = {X_num_real.shape}, stats: min={X_num_real.min():.2f}, max={X_num_real.max():.2f}"
        )
        disc_cols = []
        for col in range(X_num_real.shape[1]):
            uniq_vals = np.unique(X_num_real[:, col])
            if len(uniq_vals) <= 32 and ((uniq_vals - np.round(uniq_vals)) == 0).all():
                disc_cols.append(col)
        print("Discrete cols:", disc_cols)
        removed_first_col = False
        if model_params["num_classes"] == 0:
            # Only manipulate first column when NOT conditioning on y
            if not model_params["is_y_cond"]:
                print(
                    f"[DEBUG] Unconditional mode: X_num shape before removing y = {X_num.shape}"
                )
                y_gen = np.zeros(X_num.shape[0])
                X_num = X_num[:, 1:]
                removed_first_col = True
                print(f"[DEBUG] After removing y: X_num shape = {X_num.shape}")
            else:
                # is_y_cond = True (latent setup) -> keep all latent dims intact
                print(
                    "[DEBUG] Conditional regression on latents: keeping all latent dimensions; not treating first column as y."
                )
        if len(disc_cols):
            # Adjust indices only if we actually removed first column
            if removed_first_col:
                disc_cols_adjusted = [c - 1 for c in disc_cols if c > 0]
            else:
                disc_cols_adjusted = disc_cols
            if len(disc_cols_adjusted) > 0:
                X_num = round_columns(X_num_real, X_num, disc_cols_adjusted)

    if num_numerical_features != 0:
        print("Num shape: ", X_num.shape)
        np.save(os.path.join(parent_dir, "X_num_train"), X_num)
    if num_numerical_features < X_gen.shape[1]:
        np.save(os.path.join(parent_dir, "X_cat_train"), X_cat)
    np.save(os.path.join(parent_dir, "y_train"), y_gen)
