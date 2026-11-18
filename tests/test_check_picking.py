"""decoding.checks_draw: how the check steps pick the categorical and ordinal values.

false (the default): as before, the most probable value. true: like the final table, with the decoding
settings of the config (deepsynth/vae_cat/decode.py), so the stage scores use one rule (SCIENCE_NOTES.md §25).
"""

from pathlib import Path

import numpy as np
import pytest
import torch

from deepsynth.config import load_config
from deepsynth.fusion.decode import check_picking
from deepsynth.vae_cat.reconstruct import CheckPicking, _pick_categories, _pick_levels

FIXTURE = Path(__file__).parent / "fixtures" / "pipeline.config.yaml"
DRAW = CheckPicking(sample_cats=True, sample_ords=True, cat_temp=1.0, ord_temp=1.0)
NO_DRAW = CheckPicking(sample_cats=False, sample_ords=False, cat_temp=1.0, ord_temp=1.0)


def _logits(probabilities: list[float], missing: float, rows: int = 1) -> torch.Tensor:
    """Decoder scores whose softmax over the real classes gives `probabilities`, plus a "missing" class.

    Args:
        probabilities (list[float]): The probability of each real class.
        missing (float): The score of the "missing" class (last column).
        rows (int): Number of identical rows.

    Returns:
        torch.Tensor: (rows, classes + 1).
    """
    row = torch.tensor([*np.log(probabilities), missing], dtype=torch.float32)
    return row.repeat(rows, 1)


# ---- the joint checks (check_baseline, check_fusion)


def test_the_joint_checks_keep_their_rule_without_the_flag() -> None:
    """checks_draw false (the fixture's value): no sampling, temperature 1, exactly as before."""
    picking = check_picking(load_config(str(FIXTURE)))
    assert picking == dict(sample_cats=False, sample_ords=False, cat_temp=1.0, ord_temp=1.0)
    assert [type(v) for v in picking.values()] == [bool, bool, float, float]


def test_the_joint_checks_follow_the_decoding_settings_with_the_flag() -> None:
    """checks_draw true: the decoding settings of the config, as decode_synthetic uses them."""
    cfg = load_config(str(FIXTURE), ["decoding.checks_draw=true", "decoding.cat_temp=2.0"])
    dec = cfg.decoding
    assert check_picking(cfg) == dict(sample_cats=dec.sample_cats, sample_ords=dec.sample_ords, cat_temp=2.0,
                                      ord_temp=dec.ord_temp)


# ---- the categorical check (check_categorical_vae)


def test_without_the_flag_the_most_probable_class_is_kept_missing_included() -> None:
    """picking None: argmax over every class; the "missing" class becomes -1, as before."""
    logits = torch.cat([_logits([0.2, 0.8], missing=-5.0), _logits([0.2, 0.8], missing=5.0)])
    assert _pick_categories(logits, 2, None).tolist() == [1, -1]
    assert _pick_levels(logits, 2, None).tolist() == [1, -1]


def test_without_sampling_the_missing_class_is_never_picked() -> None:
    """The final table's rule: the "missing" class is excluded, even when its score is the highest."""
    logits = _logits([0.3, 0.7], missing=50.0)
    assert _pick_categories(logits, 2, NO_DRAW).tolist() == [1]


def test_without_sampling_ordinals_take_the_rounded_expected_level() -> None:
    """Levels 0-3 with probabilities 0.45 / 0.05 / 0.10 / 0.40: expected level 1.45, rounded to 1."""
    assert _pick_levels(_logits([0.45, 0.05, 0.10, 0.40], missing=0.0), 4, NO_DRAW).tolist() == [1]


@pytest.mark.parametrize("pick", [_pick_categories, _pick_levels])
def test_a_draw_follows_the_probabilities(pick) -> None:
    """Drawn 20,000 times at temperature 1: about 45 % / 55 %, and never the "missing" class.

    Args:
        pick: _pick_categories or _pick_levels.
    """
    torch.manual_seed(0)
    preds = pick(_logits([0.45, 0.55], missing=50.0, rows=20_000), 2, DRAW)
    assert set(preds.tolist()) == {0, 1}
    assert abs((preds == 0).mean() - 0.45) < 0.02


def test_a_draw_with_the_same_seed_gives_the_same_values() -> None:
    """The draw is random but seeded: the same seed gives the same table."""
    logits = _logits([0.3, 0.3, 0.4], missing=0.0, rows=500)
    torch.manual_seed(42)
    first = _pick_categories(logits, 3, DRAW)
    torch.manual_seed(42)
    assert np.array_equal(first, _pick_categories(logits, 3, DRAW))


def test_a_higher_temperature_flattens_the_draw() -> None:
    """Temperature 1.5 makes the rare class more frequent: 5 % becomes about 12 %."""
    torch.manual_seed(0)
    hot = CheckPicking(sample_cats=True, sample_ords=True, cat_temp=1.5, ord_temp=1.5)
    preds = _pick_categories(_logits([0.05, 0.95], missing=0.0, rows=20_000), 2, hot)
    assert abs((preds == 0).mean() - 0.123) < 0.01


# ---- the config


@pytest.mark.parametrize("value", ["1", "maybe", "draw"])     # ("yes" is YAML for true, like every boolean key)
def test_checks_draw_must_be_true_or_false(value: str) -> None:
    """A value that is not a boolean is refused, naming the key.

    Args:
        value (str): The value set on the command line.
    """
    with pytest.raises(SystemExit, match="decoding.checks_draw"):
        load_config(str(FIXTURE), [f"decoding.checks_draw={value}"])
