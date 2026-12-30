"""Tests of vae.categorical_training.ordinal_expected_level: the number of an ordinal column.

deepsynth/utils/ordinal_level.py, its use by the categorical VAE's correlation loss (vae_cat/model.py) and by the
fusion (fusion/cross_attention.py), and the config check. Made-up data only.
"""

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

import deepsynth.fusion.cross_attention as fusion_module
import deepsynth.vae_cat.model as cat_module
from deepsynth.config import load_config
from deepsynth.fusion.cross_attention import LatentFusion, decode_cat_features
from deepsynth.utils.ordinal_level import ordinal_level
from deepsynth.vae_cat.model import TabVAE as CategoricalVAE
from deepsynth.vae_cat.model import _logits_to_expected, train_vae
from deepsynth.vae_continue.model import TabVAE as ContinuousVAE

from test_pipeline_smoke import FIXTURE

CAT_CARDS, ORD_CARDS, Z_DIM = [2, 3], [4, 5], 4


def _sure_of(level: int, n_levels: int = 4, score: float = 7.0) -> torch.Tensor:
    """Raw scores of one patient sure of a level: `score` on it, 0 on the other levels and on the missing class.

    Args:
        level (int): The level the model is sure of.
        n_levels (int): Number of real levels (the missing class is added last).
        score (float): The raw score of the sure level.

    Returns:
        torch.Tensor: Shape (1, n_levels + 1).
    """
    logits = torch.zeros(1, n_levels + 1)
    logits[0, level] = score
    return logits


def _categorical_vae(seed: int = 0) -> CategoricalVAE:
    """A small untrained categorical VAE: 2 categorical and 2 ordinal columns, in eval mode.

    Args:
        seed (int): Seed of the weights.

    Returns:
        CategoricalVAE: The model.
    """
    torch.manual_seed(seed)
    return CategoricalVAE(CAT_CARDS, ORD_CARDS, emb_dim=3, hidden_dim=16, z_dim=Z_DIM).eval()


# ---------------------------------------------------------------------------
# The number
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("level, expected", [(0, 0.01), (1, 1.00), (2, 2.00), (3, 2.99)])
def test_the_table_of_the_plan(level: int, expected: float) -> None:
    """Sure of a level: sigmoid_sum gives 3.00 whatever the level, softmax gives the level.

    Args:
        level (int): The level the model is sure of.
        expected (float): The expected level, 2 decimals.
    """
    logits = _sure_of(level)
    assert ordinal_level(logits, "sigmoid_sum").item() == pytest.approx(3.00, abs=0.005)
    assert ordinal_level(logits, "softmax").item() == pytest.approx(expected, abs=0.005)


def test_sigmoid_sum_is_the_number_made_before_the_setting() -> None:
    """sigmoid_sum: exactly the sum of the sigmoids of every score, the missing one included."""
    logits = torch.randn(6, 5)
    assert torch.equal(ordinal_level(logits, "sigmoid_sum"), torch.sigmoid(logits).sum(1, keepdim=True))


def test_the_missing_class_does_not_change_the_expected_level() -> None:
    """softmax: any score on the missing class gives the same level (the real levels are rescaled to 1)."""
    logits = torch.randn(5, 4)
    other = logits.clone()
    other[:, -1] = torch.randn(5) * 10
    assert torch.allclose(ordinal_level(logits, "softmax"), ordinal_level(other, "softmax"))
    probabilities = torch.softmax(logits[:, :3], dim=1)
    assert torch.allclose(ordinal_level(logits, "softmax"), (probabilities * torch.arange(3.0)).sum(1, keepdim=True))


def test_the_expected_level_lets_the_training_learn() -> None:
    """The gradient reaches every real level and not the missing class."""
    logits = torch.randn(3, 5, requires_grad=True)
    ordinal_level(logits, "softmax").sum().backward()
    assert torch.all(logits.grad[:, :4].abs().sum(0) > 0)
    assert torch.all(logits.grad[:, 4] == 0)


def test_a_single_level_gives_zero() -> None:
    """A column with one real level (one score and the missing class): level 0 for everyone."""
    assert torch.equal(ordinal_level(torch.randn(4, 2), "softmax"), torch.zeros(4, 1))


@pytest.mark.parametrize("logits, method, message", [
    (torch.zeros(2, 5), "mean", "ordinal_expected_level"),
    (torch.zeros(5), "softmax", "ordinal logits"),
    (torch.zeros(2, 0), "softmax", "ordinal logits"),
])
def test_invalid_inputs_are_refused(logits: torch.Tensor, method: str, message: str) -> None:
    """An unknown setting, or scores that are not (patients, levels + 1), stop.

    Args:
        logits (torch.Tensor): The scores.
        method (str): The setting.
        message (str): The expected start of the message.
    """
    with pytest.raises(ValueError, match=message):
        ordinal_level(logits, method)


# ---------------------------------------------------------------------------
# The categorical VAE
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["sigmoid_sum", "softmax"])
def test_the_correlation_loss_values_use_the_setting(method: str) -> None:
    """_logits_to_expected: the categorical columns unchanged, the ordinal ones from ordinal_level.

    Args:
        method (str): The setting.
    """
    cat_logits = [torch.randn(6, c + 1) for c in CAT_CARDS]
    ord_logits = [torch.randn(6, c + 1) for c in ORD_CARDS]
    values = _logits_to_expected(cat_logits, ord_logits, method)
    for j, l in enumerate(ord_logits):
        assert torch.equal(values[:, 2 + j:3 + j], ordinal_level(l, method))
    assert torch.equal(values[:, :2], _logits_to_expected(cat_logits, [], method))


def test_the_default_keeps_the_values_made_before_the_setting() -> None:
    """Without the argument: the sum of sigmoids for the ordinal columns."""
    ord_logits = [torch.randn(6, 5)]
    assert torch.equal(_logits_to_expected([], ord_logits), torch.sigmoid(ord_logits[0]).sum(1, keepdim=True))


def _cat_data(n: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Made-up categorical and ordinal codes (-1 = missing).

    Args:
        n (int): Number of patients.

    Returns:
        tuple[np.ndarray, np.ndarray]: (n, 2) categorical codes, (n, 2) ordinal codes.
    """
    rng = np.random.default_rng(0)
    x_cat = np.column_stack([rng.integers(0, c, n) for c in CAT_CARDS])
    x_ord = np.column_stack([rng.integers(0, c, n) for c in ORD_CARDS])
    x_ord[::7, 1] = -1
    return x_cat, x_ord


TRAIN = dict(batch_size=20, epochs=1, z_dim=Z_DIM, val_ratio=0.25, patience=1, beta_init=0.1, beta_min=0.01,
             beta_max=0.5, target_kld=1.0, Kp=0.01, Ki=0.001, beta_error_sign="target_minus_kld", hidden_dim=16,
             emb_dim=3, corr_ssim_weight=0.3, learning_rate=1e-3, weight_decay=0.0, grad_clip=5.0, mask_weight=0.5,
             ssim_mask_threshold=0.0, ssim_alpha=0.5, ssim_min_batch=5, device="cpu")


def test_training_gives_the_setting_to_the_correlation_loss(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """train_vae gives the setting to every call of the correlation loss (training and validation).

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
        monkeypatch (pytest.MonkeyPatch): To record the calls.
    """
    seen, original = [], cat_module.ssim_correlation_loss

    def recording(*args: object, **kwargs: object) -> torch.Tensor:
        seen.append(kwargs["ordinal_expected_level"])
        return original(*args, **kwargs)

    monkeypatch.setattr(cat_module, "ssim_correlation_loss", recording)
    x_cat, x_ord = _cat_data()
    torch.manual_seed(0)
    train_vae(x_cat, x_ord, CAT_CARDS, ORD_CARDS, out_prefix=str(tmp_path / "vae"), ordinal_expected_level="softmax",
              **TRAIN)
    assert seen and set(seen) == {"softmax"}


def test_training_refuses_an_unknown_setting(tmp_path: Path) -> None:
    """An unknown value stops before the training starts.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    x_cat, x_ord = _cat_data()
    with pytest.raises(ValueError, match="ordinal_expected_level"):
        train_vae(x_cat, x_ord, CAT_CARDS, ORD_CARDS, out_prefix=str(tmp_path / "vae"),
                  ordinal_expected_level="mean", **TRAIN)


# ---------------------------------------------------------------------------
# The fusion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["sigmoid_sum", "softmax"])
def test_the_fusion_decodes_the_ordinal_columns_with_the_setting(method: str) -> None:
    """decode_cat_features: the categorical columns first, then each ordinal column from ordinal_level.

    Args:
        method (str): The setting.
    """
    model, z = _categorical_vae(), torch.randn(7, Z_DIM)
    values = decode_cat_features(model, z, method)
    with torch.no_grad():
        _, _, ord_logits, *_ = model.decode_from_latent(z)
    for j, l in enumerate(ord_logits):
        assert torch.allclose(values[:, len(CAT_CARDS) + j:len(CAT_CARDS) + j + 1], ordinal_level(l, method))
    assert torch.equal(decode_cat_features(model, z), decode_cat_features(model, z, "sigmoid_sum"))


def test_the_fusion_loss_gives_the_setting_to_the_decoding(monkeypatch: pytest.MonkeyPatch) -> None:
    """compute_loss decodes the batch with the setting it is given (the one C_real was computed with).

    Args:
        monkeypatch (pytest.MonkeyPatch): To record the calls.
    """
    seen, original = [], fusion_module.decode_cat_features

    def recording(cat_model: object, z: torch.Tensor, ordinal_expected_level: str = "sigmoid_sum") -> torch.Tensor:
        seen.append(ordinal_expected_level)
        return original(cat_model, z, ordinal_expected_level)

    monkeypatch.setattr(fusion_module, "decode_cat_features", recording)
    torch.manual_seed(0)
    cont = ContinuousVAE(3, hidden_dim=8, z_dim=Z_DIM, n_gmm_components=2).eval()
    fusion = LatentFusion(d_cat=Z_DIM, d_cont=Z_DIM, hidden_dim=8, nhead=2, d_tok=4, dropout=0.0, n_tok_cat=2,
                          n_tok_cont=2)
    z_cat, z_cont = torch.randn(10, Z_DIM), torch.randn(10, Z_DIM)
    z_cat_e, z_cont_e = fusion(z_cat, z_cont)
    norm = (torch.zeros(Z_DIM), torch.ones(Z_DIM))
    loss = fusion.compute_loss(z_cat, z_cont, z_cat_e, z_cont_e, _categorical_vae(), cont, norm, norm,
                               C_real=torch.zeros(len(CAT_CARDS) + len(ORD_CARDS), 3), recon_weight=0.1,
                               ordinal_expected_level="softmax")
    assert seen == ["softmax"] and torch.isfinite(loss)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def _load_with(tmp_path: Path, value: object):
    """Load the fixture config with vae.categorical_training.ordinal_expected_level replaced (None removes it).

    Args:
        tmp_path (Path): Where to write the config.
        value (object): The value.

    Returns:
        Config: The loaded config.
    """
    cfg = yaml.safe_load(FIXTURE.read_text(encoding="utf-8"))
    if value is None:
        del cfg["vae"]["categorical_training"]["ordinal_expected_level"]
    else:
        cfg["vae"]["categorical_training"]["ordinal_expected_level"] = value
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return load_config(str(path))


def test_a_config_without_the_key_says_how_to_keep_its_behaviour(tmp_path: Path) -> None:
    """A config written before the setting: the message gives the line to add.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    with pytest.raises(SystemExit) as error:
        _load_with(tmp_path, None)
    message = str(error.value)
    assert "  - vae.categorical_training.ordinal_expected_level: missing." in message
    assert "add this line under vae.categorical_training:\n          ordinal_expected_level: sigmoid_sum" in message


def test_the_setting_is_read_and_an_unknown_value_refused(tmp_path: Path) -> None:
    """softmax is read; any other text is refused.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    assert _load_with(tmp_path, "softmax").vae.categorical_training.ordinal_expected_level == "softmax"
    with pytest.raises(SystemExit) as error:
        _load_with(tmp_path, "mean")
    assert ("vae.categorical_training.ordinal_expected_level: must be one of ['sigmoid_sum', 'softmax']"
            in str(error.value))
