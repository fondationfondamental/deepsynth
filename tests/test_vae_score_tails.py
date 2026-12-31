"""Tests of the continuous VAE score on drawn values and its tail term (deepsynth/vae_continue/search.py).

vae.continuous_score.decoded_values chooses what the score compares with the real values (the mixture mean or one
draw from the mixture, as the final decoding does); tail_weight adds the tail mass error of those values.
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from deepsynth.vae_continue.model import train_vae
from deepsynth.vae_continue.search import (
    _aggregate_metrics,
    _decoder_tail_error,
    draw_mixture_values,
    evaluate_model,
)
from test_diffusion_search_tails import _load_with

N_COLS = 3
K = 2
TRAINING = dict(val_ratio=0.2, mask_weight=0.1, ssim_mask_threshold=0.5, ssim_alpha=0.5, ssim_min_batch=8,
                mean_anchor_weight=0.05, gumbel_tau=0.5, reconstruction_average="cells")
SCORE = dict(marginal_distance_weight=1.0, association_weight=1.0, val_loss_weight=0.3, kld_gap_weight=0.3,
             dead_dims_weight=0.3, latent_variance_weight=0.15, latent_independence_weight=0.15,
             dead_dim_threshold=0.05, elbo_beta=1.0, decoded_values="mean", tail_weight=0.0, tail_levels=[0.05])


def _mixture(n_rows: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Random mixture outputs of shape (n_rows, N_COLS, K).

    Args:
        n_rows (int): Number of patients.
        seed (int): Seed of the values.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]: Logits, means and log standard deviations.
    """
    gen = torch.Generator().manual_seed(seed)
    shape = (n_rows, N_COLS, K)
    return torch.randn(shape, generator=gen), torch.randn(shape, generator=gen), torch.randn(shape, generator=gen)


def _draw(seed: int, n_rows: int = 50) -> torch.Tensor:
    """Draw from a fixed mixture with a generator seeded with seed.

    Args:
        seed (int): Seed of the generator.
        n_rows (int): Number of patients.

    Returns:
        torch.Tensor: The drawn values.
    """
    return draw_mixture_values(*_mixture(n_rows), torch.Generator().manual_seed(seed))


# ---------------------------------------------------------------- draw_mixture_values


def test_the_same_seed_gives_the_same_draw() -> None:
    """Reproducible with one seed; another seed gives other values."""
    assert torch.equal(_draw(3), _draw(3))
    assert not torch.equal(_draw(3), _draw(4))


def test_the_draw_leaves_the_global_random_state_alone() -> None:
    """The next global random number is the same with or without a draw in between."""
    torch.manual_seed(0)
    expected = torch.rand(5)
    torch.manual_seed(0)
    _draw(1)
    assert torch.equal(torch.rand(5), expected)


def test_the_draw_follows_the_mixture() -> None:
    """Many draws of a two-component mixture have its mean and variance."""
    n_rows = 40000
    weights, means, sigmas = [0.3, 0.7], [-2.0, 3.0], [0.5, 1.0]
    pi_logits = torch.log(torch.tensor(weights)).expand(n_rows, 1, K).clone()
    mus = torch.tensor(means).expand(n_rows, 1, K).clone()
    log_sigmas = torch.log(torch.tensor(sigmas)).expand(n_rows, 1, K).clone()
    values = draw_mixture_values(pi_logits, mus, log_sigmas, torch.Generator().manual_seed(0)).squeeze(1)
    mean = sum(w * m for w, m in zip(weights, means))
    variance = sum(w * (s ** 2 + m ** 2) for w, m, s in zip(weights, means, sigmas)) - mean ** 2
    assert math.isclose(values.mean().item(), mean, abs_tol=0.06)
    assert math.isclose(values.var().item(), variance, rel_tol=0.03)


def test_a_sure_component_with_no_spread_gives_its_mean() -> None:
    """Weight almost 1 on one component and a tiny sigma: the draw is that component's mean."""
    pi_logits = torch.tensor([[[30.0, -30.0]]]).expand(4, N_COLS, K).clone()
    mus = torch.tensor([[[1.5, -9.0]]]).expand(4, N_COLS, K).clone()
    log_sigmas = torch.full((4, N_COLS, K), -20.0)
    values = draw_mixture_values(pi_logits, mus, log_sigmas, torch.Generator().manual_seed(0))
    assert torch.allclose(values, torch.full((4, N_COLS), 1.5), atol=1e-3)


def test_no_patient_gives_an_empty_draw() -> None:
    """Zero rows: an empty (0, n_num) result, no error."""
    assert _draw(0, n_rows=0).shape == (0, N_COLS)


def test_mismatched_shapes_are_rejected() -> None:
    """The three tensors must share one 3-D shape."""
    pi_logits, mus, log_sigmas = _mixture(5)
    with pytest.raises(ValueError, match="share one"):
        draw_mixture_values(pi_logits[:, :, :1], mus, log_sigmas, torch.Generator())
    with pytest.raises(ValueError, match="share one"):
        draw_mixture_values(pi_logits[0], mus[0], log_sigmas[0], torch.Generator())


# ---------------------------------------------------------------- tail error of the decoded values


def _frames(scale: float, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Real normal values and decoded values from the same law, multiplied by scale.

    Args:
        scale (float): 1 = same spread; below 1 = decoded values pulled toward the middle.
        seed (int): Seed of the values.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: Real and decoded values.
    """
    rng = np.random.default_rng(seed)
    cols = [f"num_{i}" for i in range(N_COLS)]
    real = pd.DataFrame(rng.normal(size=(500, N_COLS)), columns=cols)
    decoded = pd.DataFrame(scale * rng.normal(size=(500, N_COLS)), columns=cols)
    return real, decoded


def test_values_pulled_toward_the_middle_get_a_larger_tail_error() -> None:
    """Shrunk decoded values lose their tails: their error is larger than that of a same-spread draw."""
    same = _decoder_tail_error(*_frames(1.0), [0.05])
    shrunk = _decoder_tail_error(*_frames(0.5), [0.05])
    assert shrunk > same + 0.5


def test_columns_with_no_observed_value_are_left_out() -> None:
    """A fully missing column does not stop the score; the others give the same error."""
    real, decoded = _frames(0.5)
    expected = _decoder_tail_error(real, decoded, [0.05])
    real["num_empty"], decoded["num_empty"] = np.nan, np.nan
    assert _decoder_tail_error(real, decoded, [0.05]) == pytest.approx(expected)


def test_no_defined_tail_is_an_error() -> None:
    """No column, or only constant columns: the tail weight cannot be applied."""
    with pytest.raises(ValueError, match="tail_weight"):
        _decoder_tail_error(pd.DataFrame(), pd.DataFrame(), [0.05])
    constant = pd.DataFrame({"num_0": np.ones(50)})
    with pytest.raises(ValueError, match="tail_weight"):
        _decoder_tail_error(constant, constant, [0.05])


# ---------------------------------------------------------------- evaluate_model


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> tuple[torch.nn.Module, np.ndarray]:
    """A tiny continuous VAE trained on the CPU, with its data.

    Args:
        tmp_path_factory (pytest.TempPathFactory): Temporary folders (pytest fixture).

    Returns:
        tuple[torch.nn.Module, np.ndarray]: The model and the numeric data.
    """
    x_num = np.random.default_rng(0).normal(size=(200, N_COLS)).astype(np.float32)
    torch.manual_seed(0)
    model, *_ = train_vae(
        x_num, out_prefix=str(tmp_path_factory.mktemp("vae") / "vae"), batch_size=32, epochs=3, z_dim=2,
        val_ratio=0.2, patience=5, beta_init=0.01, beta_min=0.01, beta_max=0.5, target_kld=1.0, Kp=0.01,
        Ki=0.001, hidden_dim=8, corr_ssim_weight=0.0, n_gmm_components=K, learning_rate=1e-3, weight_decay=0.0,
        grad_clip=1.0, mask_weight=0.1, ssim_mask_threshold=0.5, ssim_alpha=0.5, ssim_min_batch=8,
        mean_anchor_weight=0.05, gumbel_tau=0.5, quantile_loss_weight=0.0, quantile_tail_share=0.1,
        quantile_tail_boost=3.0, device="cpu")
    return model, x_num


def _evaluate(trained: tuple, draw_seed: int = 0, **score: object) -> dict:
    """evaluate_model on the tiny model, with the global seed fixed (it draws the validation split).

    Args:
        trained (tuple): The fixture (model, data).
        draw_seed (int): Seed of the mixture draws.
        **score (object): Score settings changed from SCORE.

    Returns:
        dict: The metrics.
    """
    model, x_num = trained
    torch.manual_seed(123)
    return evaluate_model(model, x_num, None, None, [], [], 32, 1.0, "cpu", TRAINING, {**SCORE, **score},
                          draw_seed=draw_seed)


def test_the_default_settings_ignore_the_draw_seed_and_add_no_tail_metric(trained: tuple) -> None:
    """mean and weight 0: the draw seed changes nothing and the metrics have no tail_mass_error."""
    first, other = _evaluate(trained, draw_seed=0), _evaluate(trained, draw_seed=99)
    assert first == other
    assert "tail_mass_error" not in first


def test_the_default_settings_use_no_global_random_number_beyond_the_split(trained: tuple) -> None:
    """The global random state after scoring is the same with mean and with draw (the draws have their own)."""
    _evaluate(trained)
    after_mean = torch.rand(3)
    _evaluate(trained, decoded_values="draw")
    assert torch.equal(torch.rand(3), after_mean)


def test_drawn_values_are_reproducible_and_differ_from_the_mean(trained: tuple) -> None:
    """draw: same seed, same metrics; the fidelity terms differ from those of the mixture mean."""
    drawn, again = _evaluate(trained, decoded_values="draw"), _evaluate(trained, decoded_values="draw")
    assert drawn == again
    assert drawn["w1_distance"] != _evaluate(trained)["w1_distance"]
    assert drawn["w1_distance"] != _evaluate(trained, draw_seed=5, decoded_values="draw")["w1_distance"]


def test_the_tail_term_adds_weight_times_the_error(trained: tuple) -> None:
    """score(weight w) = score(weight 0) + w x tail_mass_error; the other metrics do not move."""
    off = _evaluate(trained, decoded_values="draw")
    on = _evaluate(trained, decoded_values="draw", tail_weight=2.0)
    assert on["tail_mass_error"] > 0
    assert on["score"] == pytest.approx(off["score"] + 2.0 * on["tail_mass_error"])
    assert {k: v for k, v in on.items() if k not in ("score", "tail_mass_error")} == \
        {k: v for k, v in off.items() if k != "score"}


def test_the_tail_metric_is_aggregated_only_when_every_run_has_it() -> None:
    """The search results get tail_mass_error_mean / _cv only when every run was scored on its tails."""
    base = dict(val_elbo=1.0, kld_mean=1.0, latent_var=1.0, latent_indep=0.5, dead_dims=0,
                w1_distance=0.1, frobenius_norm_normalized=0.1, score=1.0)
    with_tail = _aggregate_metrics([{**base, "tail_mass_error": 0.2}, {**base, "tail_mass_error": 0.4}])
    assert with_tail["tail_mass_error_mean"] == pytest.approx(0.3)
    assert "tail_mass_error_mean" not in _aggregate_metrics([base, base])
    assert "tail_mass_error_mean" not in _aggregate_metrics([{**base, "tail_mass_error": 0.2}, base])


# ---------------------------------------------------------------- config


def test_the_fixture_with_draws_and_a_tail_weight_loads(tmp_path: Path) -> None:
    """draw, weight 1, levels [0.05, 0.01]: valid.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    def change(cfg: dict) -> None:
        cfg["vae"]["continuous_score"].update(decoded_values="draw", tail_weight=1.0, tail_levels=[0.05, 0.01])
    assert _load_with(tmp_path, change) == ""


@pytest.mark.parametrize("key, value", [
    ("decoded_values", "median"), ("tail_weight", -0.1), ("tail_weight", "high"),
    ("tail_levels", [0.5]), ("tail_levels", [0.0]), ("tail_levels", []), ("tail_levels", 0.05),
])
def test_invalid_values_are_rejected(tmp_path: Path, key: str, value: object) -> None:
    """Unknown choices, negative weights and levels outside (0, 0.5) stop the run with the key named.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
        key (str): The key under vae.continuous_score.
        value (object): The invalid value.
    """
    def change(cfg: dict) -> None:
        cfg["vae"]["continuous_score"][key] = value
    assert f"vae.continuous_score.{key}" in _load_with(tmp_path, change)


@pytest.mark.parametrize("key", ["decoded_values", "tail_weight", "tail_levels"])
def test_a_missing_key_is_rejected(tmp_path: Path, key: str) -> None:
    """Each key is required (no defaults).

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
        key (str): The key removed.
    """
    def change(cfg: dict) -> None:
        del cfg["vae"]["continuous_score"][key]
    assert f"vae.continuous_score.{key}" in _load_with(tmp_path, change)


def test_the_categorical_score_does_not_take_these_keys(tmp_path: Path) -> None:
    """The keys belong to the continuous score only: in vae.categorical_score they are unknown keys.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    def change(cfg: dict) -> None:
        cfg["vae"]["categorical_score"]["tail_weight"] = 0.0
    assert "vae.categorical_score.tail_weight: unknown key" in _load_with(tmp_path, change)


def test_every_config_of_the_project_keeps_the_score_of_before() -> None:
    """The keys added to the configs keep today's score: mean, weight 0 (configs/tails/ holds the tail experiments)."""
    root = Path(__file__).resolve().parents[1]
    for path in [*root.glob("configs/**/*.config.yaml"), root / "tests/fixtures/pipeline.config.yaml"]:
        if path.parent.parent.name == "tails":
            continue
        score = yaml.safe_load(path.read_text(encoding="utf-8"))["vae"]["continuous_score"]
        assert (score["decoded_values"], score["tail_weight"]) == ("mean", 0.0), path
