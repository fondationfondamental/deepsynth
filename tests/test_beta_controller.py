"""The β controller of the categorical VAE (vae.categorical_training.beta_error_sign)."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from deepsynth.config import load_config
from deepsynth.utils.training_config import BETA_ERROR_SIGNS
from deepsynth.vae_cat.model import train_vae, update_beta
from test_pipeline_smoke import FIXTURE

LIMITS = {"kp": 0.01, "ki": 0.001, "beta_min": 0.01, "beta_max": 0.5}


def _step(beta: float, kld: float, sign: str, integral: float = 0.0, target: float = 2.0) -> tuple[float, float]:
    """One controller step with the gains and limits of the configs.

    Args:
        beta (float): β before the step.
        kld (float): KL of the epoch.
        sign (str): beta_error_sign.
        integral (float): Integral before the step.
        target (float): target_kld.

    Returns:
        tuple[float, float]: β and the integral after the step.
    """
    return update_beta(beta, integral, kld, target, LIMITS["kp"], LIMITS["ki"], LIMITS["beta_min"],
                       LIMITS["beta_max"], sign)


def _controller_before_the_setting(beta: float, integral: float, kld: float, target: float, kp: float, ki: float,
                                   beta_min: float, beta_max: float) -> tuple[float, float]:
    """The categorical VAE's controller as written in train_vae before beta_error_sign existed (the reference).

    Args:
        beta (float): β before the step.
        integral (float): Integral before the step.
        kld (float): KL of the epoch.
        target (float): target_kld.
        kp (float): Proportional gain.
        ki (float): Integral gain.
        beta_min (float): Lowest β.
        beta_max (float): Highest β.

    Returns:
        tuple[float, float]: β and the integral after the step.
    """
    e = target - kld
    p_term = kp * e
    saturated_low = (beta <= beta_min) and (e < 0)
    saturated_high = (beta >= beta_max) and (e > 0)
    if not (saturated_low or saturated_high):
        integral += ki * e
    beta = beta_min + p_term + integral
    return float(np.clip(beta, beta_min, beta_max)), integral


# ---------------------------------------------------------------------------
# Direction
# ---------------------------------------------------------------------------


def test_kld_above_target_raises_beta_with_the_corrected_sign() -> None:
    """KL 8 > target 2: β goes up, the latents are pulled back toward the prior."""
    beta, _ = _step(0.1, kld=8.0, sign="kld_minus_target", integral=0.09)
    assert beta > 0.1


def test_kld_below_target_lowers_beta_with_the_corrected_sign() -> None:
    """KL 0.5 < target 2: β goes down, the latents may carry more."""
    beta, _ = _step(0.1, kld=0.5, sign="kld_minus_target", integral=0.09)
    assert beta < 0.1


def test_the_former_sign_does_the_opposite() -> None:
    """target_minus_kld: KL above the target lowers β, KL below raises it."""
    assert _step(0.1, kld=8.0, sign="target_minus_kld", integral=0.09)[0] < 0.1
    assert _step(0.1, kld=0.5, sign="target_minus_kld", integral=0.09)[0] > 0.1


def test_kld_on_target_keeps_beta() -> None:
    """No error: β = beta_min + integral, as before the step."""
    for sign in BETA_ERROR_SIGNS:
        assert _step(0.1, kld=2.0, sign=sign, integral=0.09) == pytest.approx((0.1, 0.09))


def test_the_corrected_sign_settles_on_a_toy_model() -> None:
    """A toy KL that falls as β rises (KL = 1 / β): the corrected sign brings the KL to its target, the former
    sign drives β to a limit."""
    def run(sign: str) -> tuple[float, float]:
        beta, integral, kld = 0.1, 0.09, 10.0
        for _ in range(3000):
            beta, integral = update_beta(beta, integral, kld, 4.0, 0.01, 0.001, 0.01, 0.5, sign)
            kld = 1.0 / beta
        return beta, kld

    beta, kld = run("kld_minus_target")
    assert kld == pytest.approx(4.0, rel=0.01) and beta == pytest.approx(0.25, rel=0.01)
    beta, _ = run("target_minus_kld")
    assert beta in (LIMITS["beta_min"], LIMITS["beta_max"])


# ---------------------------------------------------------------------------
# Limits and the former behaviour
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sign", BETA_ERROR_SIGNS)
@pytest.mark.parametrize("kld", [0.0, 0.5, 2.0, 50.0, 1e6])
def test_beta_stays_within_its_limits(sign: str, kld: float) -> None:
    """Any KL, either sign: beta_min <= β <= beta_max.

    Args:
        sign (str): beta_error_sign.
        kld (float): KL of the epoch.
    """
    beta, _ = _step(0.1, kld=kld, sign=sign, integral=0.09)
    assert LIMITS["beta_min"] <= beta <= LIMITS["beta_max"]


def test_the_integral_stops_at_a_limit() -> None:
    """β at beta_max and an error that pushes higher: the integral is not increased (anti-windup)."""
    beta, integral = _step(LIMITS["beta_max"], kld=50.0, sign="kld_minus_target", integral=0.7)
    assert integral == 0.7 and beta == LIMITS["beta_max"]
    beta, integral = _step(LIMITS["beta_min"], kld=0.0, sign="kld_minus_target", integral=-0.3)
    assert integral == -0.3 and beta == LIMITS["beta_min"]


def test_target_minus_kld_is_exactly_the_former_controller() -> None:
    """On many random states, target_minus_kld gives bit for bit the numbers of the former code."""
    rng = np.random.default_rng(0)
    for _ in range(5000):
        beta = float(rng.uniform(0.0, 0.6))
        integral = float(rng.normal(0.0, 0.5))
        kld = float(rng.exponential(3.0))
        target, kp, ki = float(rng.uniform(0.1, 5)), float(rng.uniform(0, 0.1)), float(rng.uniform(0, 0.01))
        args = (beta, integral, kld, target, kp, ki, 0.01, 0.5)
        assert update_beta(*args, "target_minus_kld") == _controller_before_the_setting(*args)


# ---------------------------------------------------------------------------
# Invalid values
# ---------------------------------------------------------------------------


def test_an_unknown_sign_is_refused_by_update_beta() -> None:
    """A typo is an error, not a silent default."""
    with pytest.raises(ValueError, match="error_sign"):
        _step(0.1, kld=1.0, sign="plus")


def test_an_unknown_sign_is_refused_before_training() -> None:
    """train_vae checks the setting before building anything."""
    x = np.zeros((4, 1), dtype=np.int64)
    with pytest.raises(ValueError, match="beta_error_sign"):
        train_vae(x, x, [2], [2], out_prefix="unused", batch_size=2, epochs=1, z_dim=2, val_ratio=0.5, patience=1,
                  beta_init=0.1, beta_min=0.01, beta_max=0.5, target_kld=1.0, Kp=0.01, Ki=0.001,
                  beta_error_sign="minus", hidden_dim=4, emb_dim=2, corr_ssim_weight=0.0, learning_rate=0.001,
                  weight_decay=0.0, grad_clip=1.0, mask_weight=0.5, ssim_mask_threshold=0.3, ssim_alpha=0.5,
                  ssim_min_batch=2)


@pytest.mark.parametrize("value", ["plus", "", None, 1])
def test_an_invalid_config_value_is_refused(value: object, tmp_path: Path) -> None:
    """The config check refuses anything but the two signs.

    Args:
        value (object): The invalid value.
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    cfg = yaml.safe_load(FIXTURE.read_text(encoding="utf-8"))
    cfg["vae"]["categorical_training"]["beta_error_sign"] = value
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    with pytest.raises(SystemExit) as error:
        load_config(str(path))
    assert "vae.categorical_training.beta_error_sign" in str(error.value)


def test_a_missing_config_value_is_refused(tmp_path: Path) -> None:
    """The key is required, like every key.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    cfg = yaml.safe_load(FIXTURE.read_text(encoding="utf-8"))
    del cfg["vae"]["categorical_training"]["beta_error_sign"]
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    with pytest.raises(SystemExit) as error:
        load_config(str(path))
    assert "vae.categorical_training.beta_error_sign" in str(error.value)


def test_the_setting_is_only_in_the_categorical_vae(tmp_path: Path) -> None:
    """The continuous VAE already uses the corrected sign: the key there is unknown.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    cfg = yaml.safe_load(FIXTURE.read_text(encoding="utf-8"))
    cfg["vae"]["continuous_training"]["beta_error_sign"] = "kld_minus_target"
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    with pytest.raises(SystemExit) as error:
        load_config(str(path))
    assert "vae.continuous_training.beta_error_sign: unknown key" in str(error.value)
