"""Tests of vae.continuous_training.min_component_std and reconstruction_average, and of the own correlation.

deepsynth/vae_continue/model.py (the minimum width in decode_from_latent, observed_average, vae_loss, train_vae),
its rebuild from saved weights (utils/vae_rebuild.py), the search score (vae_continue/search.py), the measure of how
well each column is rebuilt from the patient's own latent (vae_continue/own_correlation.py, reconstruct.py) and the
config check. Made-up data only.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from torch.distributions import Normal

import deepsynth.vae_continue.model as model_module
import deepsynth.vae_continue.search as search_module
from deepsynth.config import as_dict, load_config
from deepsynth.utils.vae_rebuild import load_state_dict_checked, read_sizes
from deepsynth.vae_continue.model import TabVAE, observed_average, train_vae, vae_loss
from deepsynth.vae_continue.own_correlation import (format_own_correlation, lowest_own_correlation,
                                                    own_correlation_table)
from deepsynth.vae_continue.reconstruct import print_own_correlation

from test_pipeline_smoke import FIXTURE

N_COLS, Z_DIM, HIDDEN, K = 4, 3, 16, 2
COLUMNS = ["a", "b", "c", "d"]
LOSS_SETTINGS = dict(beta=0.1, mask_weight=0.5, ssim_mask_threshold=0.0, ssim_alpha=0.5, ssim_min_batch=8,
                     mean_anchor_weight=0.05, gumbel_tau=0.5)
TRAIN_SETTINGS = dict(batch_size=20, epochs=1, z_dim=Z_DIM, val_ratio=0.2, patience=1, beta_init=0.1, beta_min=0.01,
                      beta_max=0.5, target_kld=1.0, Kp=0.01, Ki=0.001, hidden_dim=HIDDEN, corr_ssim_weight=0.0,
                      n_gmm_components=K, learning_rate=1e-3, weight_decay=0.0, grad_clip=5.0, mask_weight=0.5,
                      ssim_mask_threshold=0.3, ssim_alpha=0.5, ssim_min_batch=20, mean_anchor_weight=0.05,
                      gumbel_tau=0.5, quantile_loss_weight=0.0, quantile_tail_share=0.1, quantile_tail_boost=3.0,
                      device="cpu")


def _model(seed: int = 0, **settings: object) -> TabVAE:
    """A small untrained continuous VAE, in eval mode.

    Args:
        seed (int): Seed of the weights.
        **settings (object): Extra arguments of TabVAE (min_component_std, ...).

    Returns:
        TabVAE: The model.
    """
    torch.manual_seed(seed)
    return TabVAE(N_COLS, hidden_dim=HIDDEN, z_dim=Z_DIM, n_gmm_components=K, **settings).eval()


def _data(n: int = 60, seed: int = 0) -> np.ndarray:
    """Made-up normal scores with missing cells (column c half missing).

    Args:
        n (int): Number of patients.
        seed (int): Seed.

    Returns:
        np.ndarray: float32, shape (n, N_COLS), NaN = missing.
    """
    x = np.random.default_rng(seed).normal(size=(n, N_COLS)).astype(np.float32)
    x[::2, 2] = np.nan
    return x


def _loss_inputs(x: torch.Tensor, mask: torch.Tensor, seed: int = 0) -> dict:
    """The arguments of vae_loss for a batch, from a tiny untrained model.

    Args:
        x (torch.Tensor): Values (B, N_COLS), 0 where missing.
        mask (torch.Tensor): 1 = observed (B, N_COLS).
        seed (int): Seed of the model.

    Returns:
        dict: Keyword arguments of vae_loss (without the settings).
    """
    num_mu, pi, mus, log_sigmas, cat_l, ord_l, mask_l, cat_mask_l, ord_mask_l, mu, logvar = _model(seed)(
        x, mask_num=mask)
    return dict(num_mu=num_mu, gmm_pi_logits=pi, gmm_mus=mus, gmm_log_sigmas=log_sigmas, cat_logits=cat_l,
                ord_logits=ord_l, num_mask_logits=mask_l, cat_mask_logits=cat_mask_l, ord_mask_logits=ord_mask_l,
                x_num=x, x_cat=None, x_ord=None, mask_num=mask, mask_cat=None, mask_ord=None, mu=mu, logvar=logvar)


def _cell_nll(inputs: dict) -> torch.Tensor:
    """-log p of every cell under its mixture, computed here independently of vae_loss.

    Args:
        inputs (dict): From _loss_inputs.

    Returns:
        torch.Tensor: Shape (B, N_COLS).
    """
    log_pi = torch.log_softmax(inputs["gmm_pi_logits"], dim=-1)
    sigma = torch.exp(inputs["gmm_log_sigmas"]).clamp(1e-4, 1e4)
    log_p = Normal(inputs["gmm_mus"], sigma).log_prob(inputs["x_num"].unsqueeze(-1).expand_as(inputs["gmm_mus"]))
    return -torch.logsumexp(log_pi + log_p, dim=-1)


# ---------------------------------------------------------------------------
# The minimum width
# ---------------------------------------------------------------------------


def test_the_default_model_is_the_model_made_before_the_setting() -> None:
    """min_component_std 0: same weights, no saved key, same decoder outputs as a model built without the argument."""
    old, new = _model(0), _model(0, min_component_std=0.0)
    assert list(old.state_dict()) == list(new.state_dict())
    assert "saved_min_component_std" not in new.state_dict()
    z, pattern = torch.randn(5, Z_DIM), torch.ones(5, N_COLS)
    with torch.no_grad():
        for a, b in zip(old.decode_from_latent(z, pattern), new.decode_from_latent(z, pattern)):
            if isinstance(a, torch.Tensor):
                assert torch.equal(a, b)


def test_no_width_is_below_the_minimum() -> None:
    """Even when the width head asks for the smallest width it can (clamped at exp(-5)), the width is exp(-5) + 0.2."""
    model = _model(0, min_component_std=0.2)
    with torch.no_grad():
        model.dec_gmm_logsigma[2].bias.fill_(-100.0)
        model.dec_gmm_logsigma[2].weight.zero_()
        _, _, _, log_sigmas, *_ = model.decode_from_latent(torch.randn(8, Z_DIM), torch.ones(8, N_COLS))
    widths = torch.exp(log_sigmas)
    assert torch.all(widths >= 0.2)
    assert torch.allclose(widths, torch.full_like(widths, float(np.exp(-5.0)) + 0.2), atol=1e-6)


def test_with_the_minimum_the_width_is_the_learned_width_plus_the_minimum() -> None:
    """Same weights, with and without the minimum: width with = width without + minimum, cell by cell."""
    without, with_min = _model(3), _model(3, min_component_std=0.3)
    z, pattern = torch.randn(6, Z_DIM), torch.ones(6, N_COLS)
    with torch.no_grad():
        plain = torch.exp(without.decode_from_latent(z, pattern)[3])
        floored = torch.exp(with_min.decode_from_latent(z, pattern)[3])
    assert torch.allclose(floored, plain + 0.3, atol=1e-5)


@pytest.mark.parametrize("value", [-0.1, float("nan"), float("inf"), True])
def test_an_invalid_minimum_is_refused_by_the_model(value: object) -> None:
    """A negative, undefined or infinite minimum, or a boolean, is refused.

    Args:
        value (object): The minimum.
    """
    with pytest.raises(ValueError, match="min_component_std"):
        _model(0, min_component_std=value)


def test_the_minimum_is_read_back_from_the_saved_weights() -> None:
    """A rebuilt model gets the minimum it was trained with, and decodes exactly as the model saved."""
    original = _model(1, min_component_std=0.2)
    state = original.state_dict()
    sizes = read_sizes(state, n_num=N_COLS)
    assert sizes["min_component_std"] == pytest.approx(0.2)
    rebuilt = TabVAE(N_COLS, **sizes).eval()
    load_state_dict_checked(rebuilt, state)
    z, pattern = torch.randn(4, Z_DIM), torch.ones(4, N_COLS)
    with torch.no_grad():
        assert torch.equal(original.decode_from_latent(z, pattern)[3], rebuilt.decode_from_latent(z, pattern)[3])


def test_a_model_without_minimum_is_rebuilt_without_one() -> None:
    """No minimum saved (0, or a model made before the setting): read_sizes adds nothing."""
    assert "min_component_std" not in read_sizes(_model(1).state_dict(), n_num=N_COLS)


def test_a_model_with_a_minimum_cannot_be_loaded_into_one_without() -> None:
    """The saved minimum is part of the weights: loading it into a model built without it is refused."""
    with pytest.raises(ValueError, match="does not match"):
        load_state_dict_checked(_model(0), _model(0, min_component_std=0.2).state_dict())


# ---------------------------------------------------------------------------
# The average of the likelihood term
# ---------------------------------------------------------------------------


def test_cells_is_the_average_made_before_the_setting() -> None:
    """cells: the sum over the observed cells / their number, exactly as the code before the setting."""
    values, mask = torch.randn(6, N_COLS), (torch.rand(6, N_COLS) > 0.3).float()
    assert torch.equal(observed_average(values, mask, "cells"), (values * mask).sum() / (mask.sum() + 1e-8))


def test_with_columns_repeating_the_cells_of_a_column_does_not_change_its_weight() -> None:
    """Column 0 has 2 observed cells (mean 2), column 1 has 6 (mean 5): columns gives 3.5. Doubling the cells of
    column 0 leaves it at 3.5, while cells moves."""
    values = torch.tensor([[1.0, 5.0], [3.0, 5.0], [0.0, 5.0], [0.0, 5.0], [0.0, 5.0], [0.0, 5.0]])
    mask = torch.tensor([[1.0, 1.0], [1.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
    doubled_values = values.clone()
    doubled_values[2:4, 0] = torch.tensor([1.0, 3.0])
    doubled_mask = mask.clone()
    doubled_mask[2:4, 0] = 1.0
    assert observed_average(values, mask, "columns").item() == pytest.approx(3.5)
    assert observed_average(doubled_values, doubled_mask, "columns").item() == pytest.approx(3.5)
    assert observed_average(values, mask, "cells").item() != pytest.approx(
        observed_average(doubled_values, doubled_mask, "cells").item())


def test_a_column_without_observed_cell_in_the_batch_gives_no_nan() -> None:
    """A column fully missing in the batch is left out of the mean; a batch with no observed cell gives 0."""
    values = torch.tensor([[2.0, 7.0, 4.0], [6.0, 7.0, 4.0]])
    mask = torch.tensor([[1.0, 0.0, 1.0], [1.0, 0.0, 1.0]])
    result = observed_average(values, mask, "columns")
    assert not torch.isnan(result) and result.item() == pytest.approx((4.0 + 4.0) / 2)
    nothing = observed_average(values, torch.zeros_like(mask), "columns")
    assert not torch.isnan(nothing) and nothing.item() == 0.0


def test_the_loss_with_columns_is_the_mean_of_the_column_means() -> None:
    """vae_loss with columns: rec_num = mean over the columns of the -log p of their observed cells."""
    x = torch.randn(10, N_COLS)
    mask = torch.ones(10, N_COLS)
    mask[2:, 1] = 0.0                       # b: 2 observed cells
    mask[5:, 3] = 0.0                       # d: 5 observed cells
    x = x * mask
    inputs = _loss_inputs(x, mask)
    nll = _cell_nll(inputs)
    expected = torch.stack([nll[mask[:, j] > 0, j].mean() for j in range(N_COLS)]).mean()
    rec_num = vae_loss(**inputs, **LOSS_SETTINGS, reconstruction_average="columns")[1]
    assert rec_num.item() == pytest.approx(expected.item(), rel=1e-5)
    rec_cells = vae_loss(**inputs, **LOSS_SETTINGS)[1]
    assert rec_cells.item() == pytest.approx(nll[mask > 0].mean().item(), rel=1e-5)


@pytest.mark.parametrize("call", ["observed_average", "vae_loss"])
def test_an_unknown_average_is_refused(call: str) -> None:
    """Any other text than cells or columns stops.

    Args:
        call (str): The function called.
    """
    x, mask = torch.randn(4, N_COLS), torch.ones(4, N_COLS)
    with pytest.raises(ValueError, match="reconstruction_average"):
        if call == "observed_average":
            observed_average(x, mask, "patients")
        else:
            vae_loss(**_loss_inputs(x, mask), **LOSS_SETTINGS, reconstruction_average="patients")


# ---------------------------------------------------------------------------
# Training and search
# ---------------------------------------------------------------------------


def test_training_uses_both_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """train_vae builds the model with the minimum, saves it, and gives the average to every loss call.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
        monkeypatch (pytest.MonkeyPatch): To record the loss calls.
    """
    averages, original = [], model_module.vae_loss

    def recording(*args: object, **kwargs: object) -> tuple:
        averages.append(kwargs["reconstruction_average"])
        return original(*args, **kwargs)

    monkeypatch.setattr(model_module, "vae_loss", recording)
    torch.manual_seed(0)
    model, *_ = train_vae(_data(), out_prefix=str(tmp_path / "vae"), min_component_std=0.2,
                          reconstruction_average="columns", **TRAIN_SETTINGS)
    assert model.min_component_std == pytest.approx(0.2)
    assert averages and set(averages) == {"columns"}
    saved = torch.load(tmp_path / "vae_vae.pth", map_location="cpu", weights_only=True)
    assert float(saved["saved_min_component_std"]) == pytest.approx(0.2)


def test_the_search_score_uses_the_average_of_the_training(monkeypatch: pytest.MonkeyPatch) -> None:
    """evaluate_model (score of the search and of the final runs) averages the likelihood as the training does.

    Args:
        monkeypatch (pytest.MonkeyPatch): To record the loss calls.
    """
    cfg = load_config(str(FIXTURE))
    training, score = as_dict(cfg.vae.continuous_training), as_dict(cfg.vae.continuous_score)
    training["reconstruction_average"] = "columns"
    averages, original = [], search_module.vae_loss

    def recording(*args: object, **kwargs: object) -> tuple:
        averages.append(kwargs["reconstruction_average"])
        return original(*args, **kwargs)

    monkeypatch.setattr(search_module, "vae_loss", recording)
    search_module.evaluate_model(_model(0), _data(), None, None, [], [], 16, 1.0, "cpu", training, score,
                                 draw_seed=0)
    assert averages and set(averages) == {"columns"}


# ---------------------------------------------------------------------------
# The own correlation
# ---------------------------------------------------------------------------


def test_the_own_correlation_table_has_one_row_per_column_and_leaves_the_random_state() -> None:
    """One row per column, a mean and a draw correlation in [-1, 1]; same seed, same table; the global random state
    is not used."""
    model, real = _model(0), pd.DataFrame(_data(40), columns=COLUMNS)
    latents = np.random.default_rng(3).normal(size=(40, Z_DIM)).astype(np.float32)
    before = torch.get_rng_state()
    table = own_correlation_table(model, latents, real, seed=7)
    assert torch.equal(before, torch.get_rng_state())
    assert list(table.index) == COLUMNS and list(table.columns) == ["mean", "draw"]
    assert table.abs().le(1.0).all().all()
    pd.testing.assert_frame_equal(table, own_correlation_table(model, latents, real, seed=7))


def test_a_column_the_model_rebuilds_has_a_higher_own_correlation_than_one_it_ignores() -> None:
    """Made-up decoder: column a sits on the latent value its real value was made from; the other columns sit on
    another latent value, unrelated to their real values (a neglected column). a is 1, the lowest is far below."""
    model = _model(0)
    latents = np.random.default_rng(4).normal(size=(200, Z_DIM)).astype(np.float32)
    real = pd.DataFrame(np.random.default_rng(5).normal(size=(200, N_COLS)), columns=COLUMNS)
    real["a"] = latents[:, 0]
    original = model.decode_from_latent

    def decoding(z: torch.Tensor, mask_num: torch.Tensor | None = None, *args: object) -> tuple:
        out = list(original(z, mask_num, *args))
        out[1] = torch.zeros_like(out[1])              # equal components: the mean is the component value
        out[2] = torch.empty_like(out[2])
        out[2][:, 0, :] = z[:, :1]                     # column a: on the latent value it was made from
        out[2][:, 1:, :] = z[:, 1:2].unsqueeze(-1)     # the others: on a latent value unrelated to their real values
        return tuple(out)

    model.decode_from_latent = decoding
    table = own_correlation_table(model, latents, real, seed=0)
    assert table.loc["a", "mean"] == pytest.approx(1.0)
    assert lowest_own_correlation(table)["own_correlation_lowest_mean"] < 0.3


def test_latents_of_other_patients_are_refused() -> None:
    """Row i of the latents must be real patient i: a different number of rows stops."""
    with pytest.raises(ValueError, match="same patient"):
        own_correlation_table(_model(0), np.zeros((5, Z_DIM), np.float32), pd.DataFrame(_data(6), columns=COLUMNS), 0)


def test_the_lowest_values_ignore_undefined_correlations() -> None:
    """A column without correlation (constant) is skipped; no defined value at all gives NaN."""
    table = pd.DataFrame({"mean": [0.9, np.nan, 0.4], "draw": [0.5, np.nan, 0.6]}, index=["a", "b", "c"])
    assert lowest_own_correlation(table) == {"own_correlation_lowest_mean": 0.4, "own_correlation_lowest_draw": 0.5}
    empty = lowest_own_correlation(pd.DataFrame({"mean": [np.nan], "draw": [np.nan]}, index=["a"]))
    assert all(np.isnan(v) for v in empty.values())


def test_the_printed_lines_hold_names_and_correlations_only() -> None:
    """One line per column, the lowest mean first, n/a when undefined, then the lowest values."""
    table = pd.DataFrame({"mean": [0.9, np.nan, 0.4], "draw": [0.5, 0.2, 0.6]}, index=["a", "b", "c"])
    lines = format_own_correlation(table).splitlines()
    rows = [line.split() for line in lines[3:6]]
    assert [r[0] for r in rows] == ["b", "c", "a"]
    assert rows[0][1] == "n/a" and rows[1][1:] == ["0.400", "0.600"]
    assert lines[-1] == "  lowest: mean 0.400, draw 0.200"


def test_the_check_prints_every_column_and_leaves_the_random_state(tmp_path: Path,
                                                                   capsys: pytest.CaptureFixture) -> None:
    """print_own_correlation (check_continuous_vae) rebuilds the saved model, prints one line per column, and the
    global random state after it is the one before it.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
        capsys (pytest.CaptureFixture): The printed text.
    """
    x = _data(30)
    data = pd.DataFrame(x, columns=COLUMNS)
    types = pd.DataFrame([["continue"] * N_COLS], columns=COLUMNS)
    pd.concat([types, data.astype(object)], ignore_index=True).to_csv(tmp_path / "dataset.csv", index=False)
    (tmp_path / "train_config.json").write_text(json.dumps({"continuous_cols": COLUMNS, "cat_cols": [],
                                                            "ord_cols": []}))
    torch.save(_model(2, min_component_std=0.2).state_dict(), tmp_path / "vae.pth")
    np.save(tmp_path / "latents.npy", np.random.default_rng(1).normal(size=(30, Z_DIM)).astype(np.float32))
    before = torch.get_rng_state()
    print_own_correlation(str(tmp_path / "vae.pth"), str(tmp_path / "latents.npy"), str(tmp_path / "dataset.csv"),
                          str(tmp_path / "train_config.json"), seed=0)
    assert torch.equal(before, torch.get_rng_state())
    printed = capsys.readouterr().out
    assert all(f"  {c} " in printed for c in COLUMNS) and "lowest: mean" in printed


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def _load_with(tmp_path: Path, **values: object):
    """Load the fixture config with keys of vae.continuous_training replaced (None removes the key).

    Args:
        tmp_path (Path): Where to write the config.
        **values (object): Key -> value.

    Returns:
        Config: The loaded config.
    """
    cfg = yaml.safe_load(FIXTURE.read_text(encoding="utf-8"))
    for key, value in values.items():
        if value is None:
            del cfg["vae"]["continuous_training"][key]
        else:
            cfg["vae"]["continuous_training"][key] = value
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return load_config(str(path))


def test_a_config_without_the_keys_says_how_to_keep_its_behaviour(tmp_path: Path) -> None:
    """A config written before the settings existed: one message per key, each with the line to add.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    with pytest.raises(SystemExit) as error:
        _load_with(tmp_path, min_component_std=None, reconstruction_average=None)
    message = str(error.value)
    assert "  - vae.continuous_training.min_component_std: missing." in message
    assert "add this line under vae.continuous_training:\n          min_component_std: 0" in message
    assert "  - vae.continuous_training.reconstruction_average: missing." in message
    assert "add this line under vae.continuous_training:\n          reconstruction_average: cells" in message


def test_the_settings_of_the_new_run_are_read(tmp_path: Path) -> None:
    """0.2 and columns are read as written.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    training = _load_with(tmp_path, min_component_std=0.2, reconstruction_average="columns").vae.continuous_training
    assert training.min_component_std == 0.2 and training.reconstruction_average == "columns"


@pytest.mark.parametrize("key, value, message", [
    ("min_component_std", -0.1, "vae.continuous_training.min_component_std: expected a number >= 0"),
    ("min_component_std", "wide", "vae.continuous_training.min_component_std: expected a number >= 0"),
    ("reconstruction_average", "patients",
     "vae.continuous_training.reconstruction_average: must be one of ['cells', 'columns']"),
])
def test_an_invalid_value_is_refused_by_the_config(tmp_path: Path, key: str, value: object, message: str) -> None:
    """A negative or non-numeric minimum, or an unknown average, stops at the config check.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
        key (str): The key.
        value (object): Its invalid value.
        message (str): The expected problem.
    """
    with pytest.raises(SystemExit) as error:
        _load_with(tmp_path, **{key: value})
    assert message in str(error.value)
