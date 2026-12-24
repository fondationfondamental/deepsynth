"""deepsynth/diffusion/train.py

Intent:
    Train the TabDDPM diffusion model on a prepared dataset folder that contains
    `X_num_*.npy`, `X_cat_*.npy` (optional), `y_*.npy`, and `info.json`.

Notes:
    - Called by deepsynth/diffusion/run.py and deepsynth/diffusion/search.py.
    - Training artifacts are written under `parent_dir` (e.g. `model.pt`, `model_ema.pt`).
"""

from copy import deepcopy
import torch
import os
import numpy as np
import zero
from deepsynth.diffusion.tab_ddpm.gaussian_multinomial_diffsuion import GaussianMultinomialDiffusion
from deepsynth.diffusion.tail_weighting import weighted_batches
from deepsynth.diffusion.utils import get_model, make_dataset, update_ema
import deepsynth.external.tab_ddpm_lib as lib
import json
import pandas as pd
from deepsynth.utils import output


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
        self.correlation_weight = correlation_weight
        self.target_corr_matrix = target_corr_matrix
        self.loss_history = pd.DataFrame(
            columns=["step", "mloss", "gloss", "loss", "corr_loss"]
        )
        self.log_every = 100
        self.print_every = 500
        self.ema_every = 1000

    # lowers the learning rate over the steps
    def _anneal_lr(self, step):
        """Anneal the learning rate.

        Args:
            step: Current optimization step.
        """
        frac_done = step / self.steps
        lr = self.init_lr * (1 - frac_done)
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr

    # adds noise, tries to rebuild the data, computes the error, updates the model
    def _run_step(self, x, out_dict):
        """Run a single optimization step.

        Args:
            x: Input data.
            out_dict: Output dictionary.

        Returns:
            loss_multi: Multinomial loss.
            loss_gauss: Gaussian loss.
            corr_loss: Correlation loss.
        """
        x = x.to(self.device)
        for k in out_dict:
            out_dict[k] = out_dict[k].long().to(self.device)
        self.optimizer.zero_grad()
        loss_multi, loss_gauss, pred_xstart = self.diffusion.mixed_loss(x, out_dict)

        # Correlation + variance regularization on pred_xstart (predicted x_0)
        # Operating on pred_xstart is more meaningful than on x (noisy input):
        #   - Variance loss forces std(pred_xstart)≈1 per dim → prevents latent explosion
        #   - Correlation loss aligns the predicted x_0 distribution with real latent correlations
        corr_loss = torch.tensor(0.0, device=self.device)
        if self.correlation_weight > 0 and pred_xstart is not None:
            if pred_xstart.shape[0] >= 10 and pred_xstart.shape[1] >= 2:
                # Clamp to data range: at t→T, pred_xstart is amplified by 1/sqrt(alpha_bar)→∞
                # which makes (std-1)² blow up. Clamping to [-6,6] keeps it in the data range.
                pred_for_reg = pred_xstart.clamp(-6.0, 6.0)
                pred_std_per_dim = pred_for_reg.std(dim=0)

                # Variance penalty normalised to [0,1]: max std for clamp[-6,6] is ~3.46
                # so max (std-1)²/25 ≈ 0.24, comparable with GLoss ~0.4
                var_loss = torch.mean((pred_std_per_dim - 1.0) ** 2) / 25.0

                # Correlation loss: compare batch corr of pred_xstart vs target
                corr_loss = var_loss
                if self.target_corr_matrix is not None:
                    pred_centered = pred_for_reg - pred_for_reg.mean(
                        dim=0, keepdim=True
                    )
                    pred_norm = pred_centered / (pred_std_per_dim.unsqueeze(0) + 1e-8)
                    batch_corr = torch.mm(pred_norm.t(), pred_norm) / (
                        pred_for_reg.shape[0] - 1
                    )
                    target = self.target_corr_matrix.to(self.device)
                    corr_loss = var_loss + torch.mean((batch_corr - target) ** 2)

        loss = loss_multi + loss_gauss + self.correlation_weight * corr_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.diffusion.parameters(), max_norm=1.0)
        self.optimizer.step()

        return loss_multi, loss_gauss, corr_loss

    # training loop
    def run_loop(self):
        """Run the training loop."""
        step = 0
        curr_loss_multi = 0.0
        curr_loss_gauss = 0.0
        curr_corr_loss = 0.0

        curr_count = 0
        bar = output.progress_bar(total=self.steps)                           # progress bar: terminal only
        while step < self.steps:
            x, y = next(self.train_iter)
            # For multi-conditional training, y is already a tensor of shape (B, n_cond)
            # For unconditional training, y is a scalar tensor
            out_dict = {"y": y}
            batch_loss_multi, batch_loss_gauss, batch_corr_loss = self._run_step(
                x, out_dict
            )

            self._anneal_lr(step)

            curr_count += len(x)
            curr_loss_multi += batch_loss_multi.item() * len(x)
            curr_loss_gauss += batch_loss_gauss.item() * len(x)
            curr_corr_loss += batch_corr_loss.item() * len(x)

            if (step + 1) % self.log_every == 0:
                mloss = np.around(curr_loss_multi / curr_count, 4)
                gloss = np.around(curr_loss_gauss / curr_count, 4)
                closs = np.around(curr_corr_loss / curr_count, 4)
                if (step + 1) % self.print_every == 0:
                    print(
                        f"Step {(step + 1)}/{self.steps} MLoss: {mloss} GLoss: {gloss} CLoss: {closs} Sum: {mloss + gloss + self.correlation_weight * closs}",
                        file=output.log,                                # the step line: log only
                    )
                bar.set_postfix_str(f"GLoss={gloss} CLoss={closs}")
                self.loss_history.loc[len(self.loss_history)] = [
                    step + 1,
                    mloss,
                    gloss,
                    mloss + gloss,
                    closs,
                ]
                curr_count = 0
                curr_loss_gauss = 0.0
                curr_loss_multi = 0.0
                curr_corr_loss = 0.0

            # moving average of the weights
            update_ema(
                self.ema_model.parameters(), self.diffusion._denoise_fn.parameters()
            )

            step += 1
            bar.update(1)
        bar.close()


def _prepare_latent_dataset_dir(
    latents_path: str,
    parent_dir: str,
    seed: int = 0,
    val_frac: float = 0.1,
    test_frac: float = 0.1,
    cat_npy: str | None = None,
    ord_npy: str | None = None,
    continuous_npy: str | None = None,
    cond_npy: str | None = None,
    sample_weights: np.ndarray | None = None,
) -> str:
    """Create a dataset folder compatible with make_dataset from latent + cat/ord arrays.

    If continuous_npy is provided, continuous variables are concatenated with latents
    so diffusion learns correlations between latent space (cat/ord) and continuous variables.
    With sample_weights (one per latent row, diffusion.tail_weighting), the weights of the training
    split are saved as w_train.npy, in the order of X_num_train.npy.
    """
    latents = np.load(latents_path)
    mean_latent = latents.mean(axis=0, keepdims=True)
    std_latent = latents.std(axis=0, keepdims=True)
    std_latent = np.where(std_latent < 1e-6, 1.0, std_latent)
    latents = (latents - mean_latent) / std_latent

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
    if sample_weights is not None and len(sample_weights) != n:
        raise ValueError(f"{len(sample_weights)} sampling weights for {n} latent rows: the weights must follow the "
                         "rows of the processed dataset, which the latents follow")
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
    if sample_weights is not None:
        np.save(os.path.join(out_dir, "w_train.npy"), np.asarray(sample_weights, dtype=np.float64)[train_idx])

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

    if cond_npy is not None:
        cond = np.load(cond_npy)
        if cond.shape[0] != latents.shape[0]:
            raise ValueError(
                f"cond_npy rows ({cond.shape[0]}) must match latents rows ({latents.shape[0]})"
            )
        cond = cond.astype(np.int64, copy=False)
        y_train = cond[train_idx]
        y_val = cond[val_idx]
        y_test = cond[test_idx]
    else:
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


def _train_tensors(dataset) -> tuple[torch.Tensor, torch.Tensor]:
    """The training rows and their conditions, built as lib.prepare_fast_dataloader builds them.

    Args:
        dataset (lib.Dataset): The dataset of make_dataset.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: x (latents, then the categorical columns if any) and y.
    """
    if dataset.X_cat is not None:
        if dataset.X_num is not None:
            x = torch.from_numpy(np.concatenate([dataset.X_num["train"], dataset.X_cat["train"]], axis=1)).float()
        else:
            x = torch.from_numpy(dataset.X_cat["train"]).float()
    else:
        x = torch.from_numpy(dataset.X_num["train"]).float()
    return x, torch.from_numpy(dataset.y["train"])


def train(
    parent_dir,
    real_data_path=None,
    latent_npy=None,
    continuous_npy=None,
    cond_npy=None,
    cond_cardinalities=None,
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
    gaussian_parametrization="eps",
    scheduler="cosine",
    use_min_snr=False,
    snr_gamma=5.0,
    T_dict=None,
    num_numerical_features=0,
    device=torch.device("cuda:1"),
    seed=0,
    change_val=False,
    correlation_weight=0.0,
    sample_weights=None,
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
        sample_weights: One sampling weight per latent row (diffusion.tail_weighting); batches then draw rows in
            proportion to their weight. None = uniform shuffled batches, as before this setting.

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
            cond_npy=cond_npy,
            sample_weights=sample_weights,
        )
    elif sample_weights is not None:
        raise ValueError("sample_weights needs latent_npy (the weights follow its rows)")
    if sample_weights is not None and change_val:
        # change_val redraws the train split: w_train.npy would no longer follow its rows
        raise ValueError("sample_weights cannot be combined with change_val")
    if real_data_path is None:
        raise ValueError("real_data_path is required when latent_npy is not given")
    real_data_path = os.path.normpath(real_data_path)
    parent_dir = os.path.normpath(parent_dir)

    zero.improve_reproducibility(seed)

    # When conditioning on integer-coded variables, disable y normalization
    # (y_policy='default' would standardize integer indices into floats).
    if cond_npy is not None:
        T_dict = dict(T_dict)
        T_dict["y_policy"] = None

    T = lib.Transformations(**T_dict)

    if model_type == "mlp_multicond":
        if cond_cardinalities is None:
            raise ValueError(
                "cond_cardinalities must be provided when model_type='mlp_multicond'"
            )
        model_params = dict(model_params)
        model_params["cond_cardinalities"] = list(cond_cardinalities)
        # Forward-compatible defaults so make_dataset still works (regression, y_cond=True)
        model_params.setdefault("num_classes", 0)
        model_params.setdefault("is_y_cond", True)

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
    if sample_weights is None:
        train_loader = lib.prepare_fast_dataloader(
            dataset, split="train", batch_size=batch_size
        )
    else:
        # diffusion.tail_weighting: rows drawn in proportion to their weight (deepsynth/diffusion/tail_weighting.py)
        x_train, y_train = _train_tensors(dataset)
        w_train = np.load(os.path.join(real_data_path, "w_train.npy"))
        train_loader = weighted_batches(x_train, y_train, w_train, batch_size, seed)

    diffusion = GaussianMultinomialDiffusion(
        num_classes=K,
        num_numerical_features=num_numerical_features,
        denoise_fn=model,
        gaussian_loss_type=gaussian_loss_type,
        gaussian_parametrization=gaussian_parametrization,
        num_timesteps=num_timesteps,
        scheduler=scheduler,
        device=device,
        use_min_snr=use_min_snr,
        snr_gamma=snr_gamma,
    )
    diffusion.to(device)
    diffusion.train()

    # Compute target correlation matrix from original latents
    target_corr_matrix = None
    if correlation_weight > 0 and latent_npy is not None:
        latents = np.load(latent_npy)
        print(f"[INFO] Computing target correlation matrix from latents...")
        target_corr_np = np.corrcoef(latents, rowvar=False)
        target_corr_matrix = torch.from_numpy(target_corr_np).float()
        print(f"[INFO] Target correlation matrix shape: {target_corr_matrix.shape}")
        off_diag = target_corr_np[np.triu_indices_from(target_corr_np, k=1)]
        print(
            f"[INFO] Mean |correlation| (off-diagonal, Pearson): {np.mean(np.abs(off_diag)):.4f}"
        )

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
