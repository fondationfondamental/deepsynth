"""Tests of the quantile-matching loss of the continuous VAE (vae.continuous_training.quantile_loss_weight).

Covers quantile_matching_loss (values, tails, missing values, gradients, invalid settings), its place in vae_loss
(weight 0 = the loss and the random numbers of before; one draw shared with the correlation loss), a tiny training,
and the config keys. All data are made up here.
"""

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from deepsynth.vae_continue.model import TabVAE, quantile_matching_loss, train_vae, vae_loss
from test_diffusion_search_tails import _load_with

N_ROWS, N_COLS, K = 64, 3, 2


def _normal(n: int = N_ROWS, cols: int = N_COLS, seed: int = 0) -> torch.Tensor:
    """Standard normal values.

    Args:
        n (int): Rows.
        cols (int): Columns.
        seed (int): Seed.

    Returns:
        torch.Tensor: (n, cols).
    """
    return torch.from_numpy(np.random.default_rng(seed).normal(size=(n, cols))).float()


# ---------------------------------------------------------------- quantile_matching_loss


def test_the_same_values_give_zero() -> None:
    """Drawn = real: the loss is 0."""
    x = _normal()
    assert float(quantile_matching_loss(x, x, torch.ones_like(x), 0.1, 3.0)) == 0.0


def test_only_the_distribution_matters_not_the_pairing() -> None:
    """Shuffling the drawn rows does not change the loss: drawn = real reshuffled gives 0."""
    x = _normal()
    shuffled = x[torch.randperm(N_ROWS, generator=torch.Generator().manual_seed(1))]
    assert float(quantile_matching_loss(shuffled, x, torch.ones_like(x), 0.1, 3.0)) == pytest.approx(0.0, abs=1e-12)


def test_values_pulled_toward_the_middle_give_a_positive_loss() -> None:
    """Drawn = 0.5 x real (thin tails): positive, and larger with the tail boost."""
    x = _normal()
    plain = float(quantile_matching_loss(0.5 * x, x, torch.ones_like(x), 0.1, 1.0))
    boosted = float(quantile_matching_loss(0.5 * x, x, torch.ones_like(x), 0.1, 3.0))
    assert plain > 0
    assert boosted > plain


def test_the_boost_weighs_only_the_outer_ranks() -> None:
    """20 values, tail share 0.1: only the lowest and highest rank are tails.

    Drawn = real except the largest, off by 1: weight 3 of a total 1 x 18 + 3 x 2 = 24, so 3 / 24.
    """
    real = torch.arange(20, dtype=torch.float32).unsqueeze(1)
    drawn = real.clone()
    drawn[19, 0] += 1.0
    assert float(quantile_matching_loss(drawn, real, torch.ones_like(real), 0.1, 3.0)) == pytest.approx(3 / 24)
    drawn = real.clone()
    drawn[10, 0] += 0.5                                          # a middle rank (still rank 10 after the change)
    assert float(quantile_matching_loss(drawn, real, torch.ones_like(real), 0.1, 3.0)) == pytest.approx(0.25 / 24)


def test_missing_values_are_ignored() -> None:
    """Values where the mask is 0 change nothing, on either side."""
    x = _normal()
    mask = torch.ones_like(x)
    mask[:10, 0] = 0
    base = quantile_matching_loss(0.5 * x, x, mask, 0.1, 3.0)
    drawn, real = 0.5 * x.clone(), x.clone()
    drawn[:10, 0] = 100.0
    real[:10, 0] = -100.0
    assert torch.equal(quantile_matching_loss(drawn, real, mask, 0.1, 3.0), base)


def test_columns_with_fewer_than_two_observed_values_are_skipped() -> None:
    """A column with one observed value is left out; with none left, the loss is 0."""
    x = _normal()
    mask = torch.ones_like(x)
    mask[1:, 0] = 0
    full = quantile_matching_loss(0.5 * x[:, 1:], x[:, 1:], mask[:, 1:], 0.1, 3.0)
    assert torch.equal(quantile_matching_loss(0.5 * x, x, mask, 0.1, 3.0), full)
    assert float(quantile_matching_loss(0.5 * x, x, torch.zeros_like(x), 0.1, 3.0)) == 0.0


def test_the_gradient_pushes_the_drawn_extremes_outward() -> None:
    """Thin drawn tails: the gradient moves the largest drawn value up and the smallest down."""
    x = _normal(cols=1)
    drawn = (0.5 * x).requires_grad_(True)
    quantile_matching_loss(drawn, x, torch.ones_like(x), 0.1, 3.0).backward()
    top, bottom = int(torch.argmax(drawn)), int(torch.argmin(drawn))
    assert float(drawn.grad[top, 0]) < 0                          # gradient descent raises it
    assert float(drawn.grad[bottom, 0]) > 0                       # and lowers this one


@pytest.mark.parametrize("share, boost", [(0.0, 3.0), (1.0, 3.0), (0.1, 0.5)])
def test_invalid_settings_are_rejected(share: float, boost: float) -> None:
    """A tail share outside (0, 1) or a boost below 1 is an error.

    Args:
        share (float): The tail share.
        boost (float): The tail boost.
    """
    x = _normal()
    with pytest.raises(ValueError):
        quantile_matching_loss(x, x, torch.ones_like(x), share, boost)


# ---------------------------------------------------------------- vae_loss


def _outputs(seed: int = 0) -> dict:
    """The arguments of vae_loss for a fake batch of a tiny untrained model.

    Args:
        seed (int): Seed of the model and data.

    Returns:
        dict: Positional outputs of the model and the batch, as keyword arguments of vae_loss.
    """
    torch.manual_seed(seed)
    model = TabVAE(n_num=N_COLS, z_dim=2, hidden_dim=8, n_gmm_components=K)
    x = _normal(seed=seed)
    mask = torch.ones_like(x)
    num_mu, pi, mus, log_sigmas, cat_l, ord_l, num_mask_l, cat_mask_l, ord_mask_l, mu, logvar = model(x, mask_num=mask)
    return dict(num_mu=num_mu, gmm_pi_logits=pi, gmm_mus=mus, gmm_log_sigmas=log_sigmas, cat_logits=cat_l,
                ord_logits=ord_l, num_mask_logits=num_mask_l, cat_mask_logits=cat_mask_l,
                ord_mask_logits=ord_mask_l, x_num=x, x_cat=None, x_ord=None, mask_num=mask, mask_cat=None,
                mask_ord=None, mu=mu, logvar=logvar)


SETTINGS = dict(beta=0.1, mask_weight=0.5, ssim_mask_threshold=0.0, ssim_alpha=0.5, ssim_min_batch=8,
                mean_anchor_weight=0.05, gumbel_tau=0.5)


def _loss(outputs: dict, seed: int, **weights: float) -> tuple[torch.Tensor, ...]:
    """vae_loss with a seeded random state, then the next random number (to see what was drawn).

    Args:
        outputs (dict): From _outputs.
        seed (int): Seed set just before the call.
        **weights (float): corr_ssim_weight, quantile_loss_weight, quantile_tail_share, quantile_tail_boost.

    Returns:
        tuple[torch.Tensor, ...]: The 8 outputs of vae_loss, then torch.rand(1) drawn after it.
    """
    torch.manual_seed(seed)
    result = vae_loss(**outputs, **SETTINGS, **weights)
    return (*result, torch.rand(1))


def test_weight_zero_gives_the_loss_and_random_numbers_of_before() -> None:
    """quantile_loss_weight 0: the same total as without the setting, and no random number drawn."""
    outputs = _outputs()
    without = _loss(outputs, 5)
    off = _loss(outputs, 5, quantile_loss_weight=0.0, quantile_tail_share=0.1, quantile_tail_boost=3.0)
    assert torch.equal(without[0], off[0])
    assert torch.equal(without[-1], off[-1])
    assert float(off[7]) == 0.0


def test_the_term_adds_weight_times_its_value() -> None:
    """With the correlation loss off, total(weight w) = total(weight 0) + w x quantile_loss."""
    outputs = _outputs()
    off = _loss(outputs, 5)
    on = _loss(outputs, 5, quantile_loss_weight=0.5, quantile_tail_share=0.1, quantile_tail_boost=3.0)
    assert float(on[7]) > 0
    assert float(on[0]) == pytest.approx(float(off[0]) + 0.5 * float(on[7]), rel=1e-6)


def test_the_correlation_and_quantile_losses_share_one_draw() -> None:
    """Both on: the correlation loss and the random numbers after it are those of the correlation loss alone."""
    outputs = _outputs()
    ssim_only = _loss(outputs, 5, corr_ssim_weight=0.3)
    both = _loss(outputs, 5, corr_ssim_weight=0.3, quantile_loss_weight=0.5, quantile_tail_share=0.1,
                 quantile_tail_boost=3.0)
    assert torch.equal(ssim_only[6], both[6])
    assert torch.equal(ssim_only[-1], both[-1])


def test_a_positive_weight_without_its_settings_is_rejected() -> None:
    """quantile_loss_weight > 0 needs the tail share and boost."""
    with pytest.raises(ValueError, match="quantile_tail_share"):
        vae_loss(**_outputs(), **SETTINGS, quantile_loss_weight=0.5)


# ---------------------------------------------------------------- training


def _train(tmp_path: Path, weight: float, seed: int = 0) -> dict:
    """A tiny training on the CPU.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
        weight (float): quantile_loss_weight.
        seed (int): Seed set before the training.

    Returns:
        dict: The trained weights.
    """
    torch.manual_seed(seed)
    model, *_ = train_vae(
        _normal(n=120, cols=N_COLS).numpy(), out_prefix=str(tmp_path / f"w{weight}_s{seed}"), batch_size=32,
        epochs=3, z_dim=2, val_ratio=0.2, patience=5, beta_init=0.01, beta_min=0.01, beta_max=0.5, target_kld=1.0,
        Kp=0.01, Ki=0.001, hidden_dim=8, corr_ssim_weight=0.0, n_gmm_components=K, learning_rate=1e-3,
        weight_decay=0.0, grad_clip=1.0, mask_weight=0.1, ssim_mask_threshold=0.5, ssim_alpha=0.5,
        ssim_min_batch=8, mean_anchor_weight=0.05, gumbel_tau=0.5, quantile_loss_weight=weight,
        quantile_tail_share=0.1, quantile_tail_boost=3.0, device="cpu")
    return {k: v.clone() for k, v in model.state_dict().items()}


def test_training_with_the_loss_is_reproducible_and_changes_the_model(tmp_path: Path) -> None:
    """Same seed, same model; the loss on changes the model.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    on, again, off = _train(tmp_path, 0.5), _train(tmp_path, 0.5), _train(tmp_path, 0.0)
    assert all(torch.equal(on[k], again[k]) for k in on)
    assert not all(torch.equal(on[k], off[k]) for k in on)


def test_the_log_shows_the_size_of_the_term(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """Weight > 0: each epoch line gives the unweighted quantile loss; weight 0: no such field.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
        capsys (pytest.CaptureFixture): Captured output (pytest fixture).
    """
    _train(tmp_path, 0.5)
    assert "| quantile=" in capsys.readouterr().out
    _train(tmp_path, 0.0)
    assert "quantile=" not in capsys.readouterr().out


# ---------------------------------------------------------------- config


def test_the_fixture_with_the_loss_on_loads(tmp_path: Path) -> None:
    """Weight 0.5, share 0.2, boost 5: valid.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    def change(cfg: dict) -> None:
        cfg["vae"]["continuous_training"].update(quantile_loss_weight=0.5, quantile_tail_share=0.2,
                                                 quantile_tail_boost=5.0)
    assert _load_with(tmp_path, change) == ""


@pytest.mark.parametrize("key, value", [
    ("quantile_loss_weight", -0.1), ("quantile_tail_share", 0.0), ("quantile_tail_share", 0.6),
    ("quantile_tail_boost", 0.9), ("quantile_loss_weight", "strong"),
])
def test_invalid_values_are_rejected(tmp_path: Path, key: str, value: object) -> None:
    """Out-of-range or mistyped values stop the run with the key named.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
        key (str): The key under vae.continuous_training.
        value (object): The invalid value.
    """
    def change(cfg: dict) -> None:
        cfg["vae"]["continuous_training"][key] = value
    assert f"vae.continuous_training.{key}" in _load_with(tmp_path, change)


@pytest.mark.parametrize("key", ["quantile_loss_weight", "quantile_tail_share", "quantile_tail_boost"])
def test_a_missing_key_is_rejected(tmp_path: Path, key: str) -> None:
    """Each key is required (no defaults).

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
        key (str): The key removed.
    """
    def change(cfg: dict) -> None:
        del cfg["vae"]["continuous_training"][key]
    assert f"vae.continuous_training.{key}" in _load_with(tmp_path, change)


def test_every_config_of_the_project_keeps_the_loss_off() -> None:
    """The keys added to the configs keep today's training: weight 0 (configs/tails/ holds the tail experiments)."""
    root = Path(__file__).resolve().parents[1]
    for path in [*root.glob("configs/**/*.config.yaml"), root / "tests/fixtures/pipeline.config.yaml"]:
        if path.parent.parent.name == "tails":
            continue
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert cfg["vae"]["continuous_training"]["quantile_loss_weight"] == 0.0, path
