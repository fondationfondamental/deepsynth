"""The two latent-shrinking rules of decoding (decoding.cont_std_max, decoding.block_std_max_ratio), on fake latents."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from deepsynth.config import load_config
from deepsynth.fusion.decode import shrink_block, shrink_rules
from deepsynth.vae_continue.decode import describe_shrink, shrink_latents
from test_pipeline_smoke import ROOT, _single_input, _tiny_config

FIXTURE = Path(__file__).parent / "fixtures" / "pipeline.config.yaml"


def _latents(std: float, seed: int = 0) -> np.ndarray:
    """Fake float32 latents (500 x 8) centred at 0 with a given std, as the decoder receives them.

    Args:
        std (float): Their standard deviation.
        seed (int): The seed.

    Returns:
        np.ndarray: Shape (500, 8), float32.
    """
    return np.random.default_rng(seed).normal(0.0, std, size=(500, 8)).astype(np.float32)


def _old_cont_rule(latents: np.ndarray) -> np.ndarray:
    """The continuous rule exactly as it was written before decoding.cont_std_max existed.

    Args:
        latents (np.ndarray): The latents.

    Returns:
        np.ndarray: The latents after the rule.
    """
    current_std = latents.std()
    target_std = 1.0
    if current_std > target_std * 1.2:
        latents = latents * (target_std / current_std)
    return latents


def _old_block_rule(latents: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """The block rule exactly as it was written before decoding.block_std_max_ratio existed.

    Args:
        latents (np.ndarray): The denormalised block.
        mean (np.ndarray): Its per-dimension training means.
        std (np.ndarray): Its per-dimension training stds.

    Returns:
        np.ndarray: The block after the rule.
    """
    target_std = float(std.mean())
    current_std = float(latents.std())
    if current_std > target_std * 1.5:
        latents = mean + (latents - mean) * (target_std / current_std)
    return latents


# ---- decoding.cont_std_max --------------------------------------------------------------------------

@pytest.mark.parametrize("std", [0.8, 1.1, 1.2, 1.226, 1.5, 3.0])
def test_cont_std_max_1_2_is_todays_rule_bit_for_bit(std: float) -> None:
    """With 1.2, the output is identical (not just close) to the code before the setting, fired or not.

    Args:
        std (float): The std of the fake latents.
    """
    latents = _latents(std)
    shrunk, _ = shrink_latents(latents, 1.2)
    np.testing.assert_array_equal(shrunk, _old_cont_rule(latents))
    assert shrunk.dtype == latents.dtype


def test_above_the_limit_the_latents_get_std_one() -> None:
    """std 1.5 > 1.2: every latent is divided by 1.5 (the global std becomes 1); the factor is returned."""
    latents = _latents(1.5)
    shrunk, factor = shrink_latents(latents, 1.2)
    assert factor == pytest.approx(1 / latents.std()) and shrunk.std() == pytest.approx(1.0, abs=1e-5)


def test_at_or_below_the_limit_nothing_changes() -> None:
    """std 1.1 <= 1.2: the same array comes back, no factor."""
    latents = _latents(1.1)
    shrunk, factor = shrink_latents(latents, 1.2)
    assert shrunk is latents and factor is None


@pytest.mark.parametrize("std", [0.5, 1.5, 10.0])
def test_null_never_shrinks(std: float) -> None:
    """null (None): any latents pass unchanged, even with a large std.

    Args:
        std (float): The std of the fake latents.
    """
    latents = _latents(std)
    shrunk, factor = shrink_latents(latents, None)
    assert shrunk is latents and factor is None


def test_dimensions_with_different_means_raise_the_global_std() -> None:
    """Two groups of dimensions, each of std 1, centred at +1 and -1: the global std is ~1.41 and the rule fires,
    although every dimension has the right spread. The log shows both numbers."""
    rng = np.random.default_rng(0)
    latents = np.c_[rng.normal(1, 1, (2000, 4)), rng.normal(-1, 1, (2000, 4))].astype(np.float32)
    _, factor = shrink_latents(latents, 1.2)
    line = describe_shrink(latents, 1.2, factor)
    global_std = float(line.split("global std ")[1].split(",")[0])
    per_dimension = float(line.split("mean per-dimension std ")[1].split(";")[0])
    assert factor is not None
    assert global_std == pytest.approx(np.sqrt(2), abs=0.02) and per_dimension == pytest.approx(1.0, abs=0.02)


def test_the_log_says_whether_the_rule_fired() -> None:
    """Three cases, three different lines: fired (with the factor), did not fire, off."""
    big, small = _latents(1.5), _latents(1.0)
    assert "fired: all latents x 0.6" in describe_shrink(big, 1.2, shrink_latents(big, 1.2)[1])
    assert "did not fire" in describe_shrink(small, 1.2, None)
    assert "off (decoding.cont_std_max: null)" in describe_shrink(big, None, None)


# ---- decoding.block_std_max_ratio -------------------------------------------------------------------

def _block(spread: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A fake denormalised block and its training stats (means 0.5, stds 1), spread times too wide.

    Args:
        spread (float): How many times wider than the training stds the block is.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: The block (500 x 8), the means, the stds (float32).
    """
    mean = np.full(8, 0.5, dtype=np.float32)
    std = np.ones(8, dtype=np.float32)
    return (mean + _latents(spread)).astype(np.float32), mean, std


@pytest.mark.parametrize("spread", [1.0, 1.4, 1.6, 3.0])
def test_block_ratio_1_5_is_todays_rule_bit_for_bit(spread: float, capsys: pytest.CaptureFixture[str]) -> None:
    """With 1.5, the block is identical to the code before the setting, fired or not.

    Args:
        spread (float): How much wider than training the block is.
        capsys (pytest.CaptureFixture[str]): Captured output (pytest fixture).
    """
    block, mean, std = _block(spread)
    np.testing.assert_array_equal(shrink_block(block, mean, std, 1.5, "Cont"), _old_block_rule(block, mean, std))


def test_block_null_never_shrinks(capsys: pytest.CaptureFixture[str]) -> None:
    """null: a block 3 times too wide passes unchanged, and the log says the rule is off.

    Args:
        capsys (pytest.CaptureFixture[str]): Captured output (pytest fixture).
    """
    block, mean, std = _block(3.0)
    assert shrink_block(block, mean, std, None, "Cat ") is block
    assert "block rescaling off" in capsys.readouterr().out


def test_block_log_says_whether_the_rule_fired(capsys: pytest.CaptureFixture[str]) -> None:
    """3 times too wide with 1.5: fired; as wide as training: did not fire.

    Args:
        capsys (pytest.CaptureFixture[str]): Captured output (pytest fixture).
    """
    shrink_block(*_block(3.0), 1.5, "Cont")
    assert "block rescaling fired" in capsys.readouterr().out
    shrink_block(*_block(1.0), 1.5, "Cont")
    assert "block rescaling did not fire" in capsys.readouterr().out


# ---- config ------------------------------------------------------------------------------------------

def test_the_fixture_keeps_todays_values() -> None:
    """The test config has 1.2 and 1.5, the values of every run before the settings existed."""
    cfg = load_config(str(FIXTURE))
    assert shrink_rules(cfg) == {"cont_std_max": 1.2, "block_std_max_ratio": 1.5}


def test_null_turns_both_rules_off() -> None:
    """null is accepted and reaches the steps as None."""
    cfg = load_config(str(FIXTURE), ["decoding.cont_std_max=null", "decoding.block_std_max_ratio=null"])
    assert shrink_rules(cfg) == {"cont_std_max": None, "block_std_max_ratio": None}


def test_a_number_reaches_the_steps_as_a_float() -> None:
    """2 (an integer in YAML) is given to the steps as 2.0."""
    cfg = load_config(str(FIXTURE), ["decoding.cont_std_max=2"])
    assert cfg.decoding.cont_std_max == 2.0 and isinstance(cfg.decoding.cont_std_max, float)


@pytest.mark.parametrize("key", ["cont_std_max", "block_std_max_ratio"])
@pytest.mark.parametrize("value", ["0", "-1", "big", "true"])
def test_invalid_values_are_refused(key: str, value: str) -> None:
    """0, a negative number, text and a boolean are refused, with the key named.

    Args:
        key (str): The decoding key.
        value (str): The invalid value.
    """
    with pytest.raises(SystemExit, match=f"decoding.{key}"):
        load_config(str(FIXTURE), [f"decoding.{key}={value}"])


@pytest.mark.parametrize("key", ["cont_std_max", "block_std_max_ratio"])
def test_a_missing_key_is_refused(key: str, tmp_path: Path) -> None:
    """Every key is required: a config without it stops, with the key named.

    Args:
        key (str): The decoding key.
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    text = "".join(line for line in FIXTURE.read_text().splitlines(keepends=True)
                   if not line.startswith(f"  {key}:"))
    config = tmp_path / "cfg.yaml"
    config.write_text(text)
    with pytest.raises(SystemExit, match=f"decoding.{key}"):
        load_config(str(config))


# ---- whole pipeline ----------------------------------------------------------------------------------

@pytest.mark.slow
def test_the_whole_pipeline_runs_with_both_rules_off(tmp_path: Path) -> None:
    """run_pipeline.py on fake data with both rules null: it finishes, and the decoding logs say the rules are off.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    config = tmp_path / "off.config.yaml"
    _tiny_config(config, _single_input(tmp_path))
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    cfg["decoding"].update({"cont_std_max": None, "block_std_max_ratio": None})
    config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    done = subprocess.run([sys.executable, str(ROOT / "run_pipeline.py"), "--config", str(config)],
                          cwd=tmp_path, capture_output=True, text=True, timeout=1800)
    assert done.returncode == 0, f"the pipeline failed:\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}"

    logs = "".join(p.read_text(encoding="utf-8")
                   for p in next((tmp_path / "experiments").iterdir()).glob("logs/*.log"))
    assert "Latent rescaling off (decoding.cont_std_max: null)" in logs
    assert "block rescaling off (decoding.block_std_max_ratio: null)" in logs
    assert "rescaling fired" not in logs
