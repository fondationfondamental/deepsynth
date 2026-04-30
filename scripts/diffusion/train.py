"""scripts/train.py

Intent:
    Train the TabDDPM diffusion model on a prepared dataset folder that contains
    `X_num_*.npy`, `X_cat_*.npy` (optional), `y_*.npy`, and `info.json`.

Notes:
    - This script is usually invoked via `scripts/pipeline.py --train`.
    - Training artifacts are written under `parent_dir` (e.g. `model.pt`, `model_ema.pt`).
"""

from copy import deepcopy
import torch
import os
import numpy as np
import zero
from tab_ddpm.gaussian_multinomial_diffsuion import GaussianMultinomialDiffusion
from scripts.utils.utils_train import get_model, make_dataset, update_ema
import lib
import json
import pandas as pd


class Trainer:
    """Small training loop wrapper for the diffusion model.

    The diffusion implementation exposes `mixed_loss`; this wrapper performs
    optimization, EMA updates, and loss logging.
    """

    def __init__(
        self,
        diffusion,
        train_iter,
        lr,
        weight_decay,
        steps,
        device=torch.device("cuda:1"),
        correlation_weight=0.0,
        target_corr_matrix=None,
    ):
        """Initialize the trainer.

        Args:
            diffusion: Diffusion model instance.
            train_iter: Training data iterator.
            lr: Learning rate.
            weight_decay: AdamW weight decay.
            steps: Number of optimization steps.
            device: Torch device.
            correlation_weight: Weight for correlation preservation loss.
            target_corr_matrix: Target correlation matrix to preserve (from original VAE latents).
        """
        self.diffusion = diffusion
        self.ema_model = deepcopy(self.diffusion._denoise_fn)
        for param in self.ema_model.parameters():
            param.detach_()

        self.train_iter = train_iter
        self.steps = steps
        self.init_lr = lr
        self.optimizer = torch.optim.AdamW(
            self.diffusion.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.device = device
        self.loss_history = pd.DataFrame(
            columns=["step", "mloss", "gloss", "corr_loss", "loss"]
        )
        self.log_every = 100
        self.print_every = 500
        self.ema_every = 1000

        # Correlation preservation
        self.correlation_weight = correlation_weight
        self.target_corr_matrix = target_corr_matrix
        if target_corr_matrix is not None:
            self.target_corr_matrix = (
                torch.from_numpy(target_corr_matrix).float().to(device)
            )

    # diminue le learning rate au fil des itérations
    def _anneal_lr(self, step):
        """Anneal the learning rate.

        Args:
            step: Current optimization step.
        """
        frac_done = step / self.steps
        lr = self.init_lr * (1 - frac_done)
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr

    # bruite + essaie de reconstruire les données + calcul erreur + corrige modèle
    def _run_step(self, x, out_dict):
        """Run a single optimization step.

        Args:
            x: Input data.
            out_dict: Output dictionary.

        Returns:
            loss_multi: Multinomial loss.
            loss_gauss: Gaussian loss.
            corr_loss: Correlation preservation loss.
        """
        x = x.to(self.device)
        for k in out_dict:
            out_dict[k] = out_dict[k].long().to(self.device)
        self.optimizer.zero_grad()
        loss_multi, loss_gauss = self.diffusion.mixed_loss(x, out_dict)

        # Add correlation preservation loss
        corr_loss = torch.tensor(0.0).to(self.device)
        if self.correlation_weight > 0 and self.target_corr_matrix is not None:
            # Compute correlation matrix of current batch
            x_centered = x - x.mean(dim=0, keepdim=True)
            x_std = x.std(dim=0, keepdim=True) + 1e-8
            x_normalized = x_centered / x_std
            batch_corr = torch.mm(x_normalized.t(), x_normalized) / (x.shape[0] - 1)

            # Compare to target correlation matrix
            corr_loss = torch.mean((batch_corr - self.target_corr_matrix) ** 2)

        loss = loss_multi + loss_gauss + self.correlation_weight * corr_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.diffusion.parameters(), max_norm=1.0)
        self.optimizer.step()

        return loss_multi, loss_gauss, corr_loss

    # boucle d'entraînement
    def run_loop(self):
        """Run the training loop."""
        step = 0
        curr_loss_multi = 0.0
        curr_loss_gauss = 0.0
        curr_loss_corr = 0.0

        curr_count = 0
        while step < self.steps:
            x, out_dict = next(self.train_iter)
            out_dict = {"y": out_dict}
            batch_loss_multi, batch_loss_gauss, batch_loss_corr = self._run_step(
                x, out_dict
            )

            self._anneal_lr(step)

            curr_count += len(x)
            curr_loss_multi += batch_loss_multi.item() * len(x)
            curr_loss_gauss += batch_loss_gauss.item() * len(x)
            curr_loss_corr += batch_loss_corr.item() * len(x)

            if (step + 1) % self.log_every == 0:
                mloss = np.around(curr_loss_multi / curr_count, 4)
                gloss = np.around(curr_loss_gauss / curr_count, 4)
                closs = np.around(curr_loss_corr / curr_count, 4)
                if (step + 1) % self.print_every == 0:
                    print(
                        f"Step {(step + 1)}/{self.steps} MLoss: {mloss} GLoss: {gloss} CLoss: {closs} Sum: {mloss + gloss + closs}"
                    )
                self.loss_history.loc[len(self.loss_history)] = [
                    step + 1,
                    mloss,
                    gloss,
                    closs,
                    mloss + gloss + closs,
                ]
                curr_count = 0
                curr_loss_gauss = 0.0
                curr_loss_multi = 0.0
                curr_loss_corr = 0.0

            # moyenne glissante des poids
            update_ema(
                self.ema_model.parameters(), self.diffusion._denoise_fn.parameters()
            )

            step += 1


def _prepare_latent_dataset_dir(
    latents_path: str,
    parent_dir: str,
    seed: int = 0,
    val_frac: float = 0.1,
    test_frac: float = 0.1,
    cat_npy: str | None = None,
    ord_npy: str | None = None,
    continuous_npy: str | None = None,
) -> str:
    """Create a dataset folder compatible with make_dataset from latent + cat/ord arrays.

    If continuous_npy is provided, continuous variables are concatenated with latents
    so diffusion learns correlations between latent space (cat/ord) and continuous variables.
    """
    latents = np.load(latents_path)
    # Whitening is disabled - latents are in raw VAE space
    # We compute stats for potential denormalization during sampling
    mean_latent = latents.mean(axis=0, keepdims=True)
    std_latent = latents.std(axis=0, keepdims=True)
    std_latent = np.where(std_latent < 1e-6, 1.0, std_latent)
    # No normalization applied to preserve latent space structure

    # Concatenate continuous variables with latents if provided
    if continuous_npy is not None:
        X_continuous = np.load(continuous_npy)
        if X_continuous.shape[0] != latents.shape[0]:
            raise ValueError("continuous_npy rows must match latents rows")
        # Standardize continuous variables
        mean_cont = X_continuous.mean(axis=0, keepdims=True)
        std_cont = X_continuous.std(axis=0, keepdims=True)
        std_cont = np.where(std_cont < 1e-6, 1.0, std_cont)
        X_continuous = (X_continuous - mean_cont) / std_cont
        # Concatenate [latents | continuous]
        latents = np.concatenate([latents, X_continuous], axis=1)
        n_continuous = X_continuous.shape[1]
    else:
        mean_cont = None
        std_cont = None
        n_continuous = 0
    X_cat = np.load(cat_npy) if cat_npy is not None else None
    X_ord = np.load(ord_npy) if ord_npy is not None else None
    if X_cat is not None and X_cat.shape[0] != latents.shape[0]:
        raise ValueError("cat_npy rows must match latents rows")
    if X_ord is not None and X_ord.shape[0] != latents.shape[0]:
        raise ValueError("ord_npy rows must match latents rows")
    n = latents.shape[0]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_test = int(n * test_frac)
    n_val = int(n * val_frac)
    n_train = n - n_val - n_test
    train_idx = perm[:n_train]
    val_idx = perm[n_train : n_train + n_val]
    test_idx = perm[n_train + n_val :]

    out_dir = os.path.join(parent_dir, "vae_latents_dataset")
    os.makedirs(out_dir, exist_ok=True)

    np.save(os.path.join(out_dir, "X_num_train.npy"), latents[train_idx])
    np.save(os.path.join(out_dir, "X_num_val.npy"), latents[val_idx])
    np.save(os.path.join(out_dir, "X_num_test.npy"), latents[test_idx])

    stats_path = os.path.join(parent_dir, "latent_stats.npz")
    if mean_cont is not None:
        np.savez(
            stats_path,
            mean_latent=mean_latent,
            std_latent=std_latent,
            mean_cont=mean_cont,
            std_cont=std_cont,
            n_continuous=n_continuous,
        )
    else:
        np.savez(
            stats_path, mean_latent=mean_latent, std_latent=std_latent, n_continuous=0
        )

    if X_cat is not None or X_ord is not None:
        cat_parts = []
        if X_cat is not None:
            cat_parts.append(X_cat.astype(np.int64, copy=False))
        if X_ord is not None:
            cat_parts.append(X_ord.astype(np.int64, copy=False))
        X_cat_all = (
            np.concatenate(cat_parts, axis=1) if len(cat_parts) > 1 else cat_parts[0]
        )
        np.save(os.path.join(out_dir, "X_cat_train.npy"), X_cat_all[train_idx])
        np.save(os.path.join(out_dir, "X_cat_val.npy"), X_cat_all[val_idx])
        np.save(os.path.join(out_dir, "X_cat_test.npy"), X_cat_all[test_idx])

    y_train = np.zeros((n_train, 1), dtype=np.float32)
    y_val = np.zeros((n_val, 1), dtype=np.float32)
    y_test = np.zeros((n_test, 1), dtype=np.float32)
    np.save(os.path.join(out_dir, "y_train.npy"), y_train)
    np.save(os.path.join(out_dir, "y_val.npy"), y_val)
    np.save(os.path.join(out_dir, "y_test.npy"), y_test)

    n_cat_features = 0
    if X_cat is not None:
        n_cat_features += int(X_cat.shape[1])
    if X_ord is not None:
        n_cat_features += int(X_ord.shape[1])
    info = {
        "task_type": "regression",
        "n_classes": None,
        "train_size": int(n_train),
        "val_size": int(n_val),
        "test_size": int(n_test),
        "n_num_features": int(latents.shape[1]),
        "n_cat_features": int(n_cat_features),
    }
    with open(os.path.join(out_dir, "info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)

    return out_dir


def train(
    parent_dir,
    real_data_path="data/higgs-small",
    latent_npy=None,
    continuous_npy=None,
    latent_val_frac=0.1,
    latent_test_frac=0.1,
    steps=1000,
    lr=0.002,
    weight_decay=1e-4,
    batch_size=1024,
    model_type="mlp",
    model_params=None,
    num_timesteps=1000,
    gaussian_loss_type="mse",
    scheduler="cosine",
    T_dict=None,
    num_numerical_features=0,
    device=torch.device("cuda:1"),
    seed=0,
    change_val=False,
    correlation_weight=0.0,
) -> None:
    """Train a diffusion model and write checkpoints/losses under `parent_dir`.

    Args:
        parent_dir: Output directory for model artifacts.
        real_data_path: Prepared dataset directory (with `.npy` + `info.json`).
        steps: Number of optimization steps.
        lr: Learning rate.
        weight_decay: AdamW weight decay.
        batch_size: Batch size.
        model_type: Denoiser backbone name (e.g. `mlp`, `resnet`).
        model_params: Backbone parameters (mutated in-place to set `d_in`).
        num_timesteps: Diffusion time steps.
        gaussian_loss_type: Loss type for numeric part.
        scheduler: Noise scheduler name.
        T_dict: Transformation config dict (see `lib.Transformations`).
        num_numerical_features: Unused in this script (kept for config compatibility).
        device: Torch device.
        seed: Random seed.
        change_val: If True, uses a randomized train/val split via `lib.change_val`.

    Returns:
        None.
    """
    if latent_npy is not None:
        real_data_path = _prepare_latent_dataset_dir(
            latents_path=latent_npy,
            parent_dir=parent_dir,
            seed=seed,
            val_frac=latent_val_frac,
            test_frac=latent_test_frac,
            continuous_npy=continuous_npy,
        )
    real_data_path = os.path.normpath(real_data_path)
    parent_dir = os.path.normpath(parent_dir)

    zero.improve_reproducibility(seed)

    T = lib.Transformations(**T_dict)

    dataset = make_dataset(
        real_data_path,
        T,
        num_classes=model_params["num_classes"],
        is_y_cond=model_params["is_y_cond"],
        change_val=change_val,
    )

    K = np.array(dataset.get_category_sizes("train"))
    if len(K) == 0 or T_dict["cat_encoding"] == "one-hot":
        K = np.array([0])
    print(K)

    num_numerical_features = (
        dataset.X_num["train"].shape[1] if dataset.X_num is not None else 0
    )
    d_in = np.sum(K) + num_numerical_features
    model_params["d_in"] = d_in
    print(d_in)

    print(model_params)
    model = get_model(
        model_type,
        model_params,
        num_numerical_features,
        category_sizes=dataset.get_category_sizes("train"),
    )
    model.to(device)

    # train_loader = lib.prepare_beton_loader(dataset, split='train', batch_size=batch_size)
    train_loader = lib.prepare_fast_dataloader(
        dataset, split="train", batch_size=batch_size
    )

    diffusion = GaussianMultinomialDiffusion(
        num_classes=K,
        num_numerical_features=num_numerical_features,
        denoise_fn=model,
        gaussian_loss_type=gaussian_loss_type,
        num_timesteps=num_timesteps,
        scheduler=scheduler,
        device=device,
    )
    diffusion.to(device)
    diffusion.train()

    # Compute target correlation matrix from original VAE latents (before whitening)
    target_corr_matrix = None
    if latent_npy is not None:
        print(
            f"[INFO] Computing target correlation matrix from original VAE latents..."
        )
        original_latents = np.load(latent_npy)
        # Compute correlation matrix
        target_corr_matrix = np.corrcoef(original_latents, rowvar=False)
        print(f"[INFO] Target correlation matrix shape: {target_corr_matrix.shape}")
        print(
            f"[INFO] Mean correlation (off-diagonal): {np.abs(target_corr_matrix[np.triu_indices_from(target_corr_matrix, k=1)]).mean():.4f}"
        )

        # Save target correlation matrix for use during sampling
        target_corr_path = os.path.join(parent_dir, "target_corr.npy")
        np.save(target_corr_path, target_corr_matrix)
        print(f"[INFO] Saved target correlation matrix to {target_corr_path}")

    trainer = Trainer(
        diffusion,
        train_loader,
        lr=lr,
        weight_decay=weight_decay,
        steps=steps,
        device=device,
        correlation_weight=correlation_weight,
        target_corr_matrix=target_corr_matrix,
    )
    trainer.run_loop()

    trainer.loss_history.to_csv(os.path.join(parent_dir, "loss.csv"), index=False)
    torch.save(diffusion._denoise_fn.state_dict(), os.path.join(parent_dir, "model.pt"))
    torch.save(trainer.ema_model.state_dict(), os.path.join(parent_dir, "model_ema.pt"))
