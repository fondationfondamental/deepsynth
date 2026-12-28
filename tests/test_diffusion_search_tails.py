"""The diffusion search: tail term in the score (diffusion.score_tail_weight) and the searched denoiser width
(diffusion.search.hidden_layers). Fake data only."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from deepsynth.config import load_config
from deepsynth.diffusion.run import searched_hidden_layers
from deepsynth.diffusion.search import (DiffusionConfig, _fidelity_stats, _phase1_configs, _phase3_configs, _score,
                                        get_config_key)
from test_pipeline_smoke import FIXTURE

SAMPLING = {"sample_batch_size": 500, "clip_low": -4.0, "clip_high": 4.0, "sample_cats": True, "sample_ords": True,
            "cat_temp": 1.5, "ord_temp": 1.5}
GRID = {"steps": [100], "num_timesteps": [50], "lr": [1e-3, 1e-4], "scheduler": ["linear", "cosine"]}
FALLBACK = {"steps": 100, "num_timesteps": 50, "lr": 2e-5, "scheduler": "linear", "hidden_layers": [64, 64]}
STATS = {"latent_mean_abs": 0.03, "latent_std_abs_err": 0.07, "mean_jsd": 0.02, "mean_wasserstein": 0.05,
         "frobenius_norm_normalized": 0.11, "tail_mass_error": 0.4}


# ---------------------------------------------------------------------------
# The score
# ---------------------------------------------------------------------------


def _score_before_the_setting(stats: dict, latent_weight: float) -> float:
    """The search score as written before diffusion.score_tail_weight existed (the reference).

    Args:
        stats (dict): The candidate's statistics.
        latent_weight (float): diffusion.score_latent_weight.

    Returns:
        float: The score.
    """
    stat_score = stats["latent_mean_abs"] + stats["latent_std_abs_err"]
    if "mean_jsd" in stats:
        fidelity_score = stats["mean_jsd"] + stats["mean_wasserstein"] + stats["frobenius_norm_normalized"]
        return fidelity_score + latent_weight * stat_score
    return stat_score


def test_weight_0_is_the_former_score_bit_for_bit() -> None:
    """On many random candidates, weight 0 gives exactly the former score (with and without decoded data)."""
    rng = np.random.default_rng(0)
    for _ in range(2000):
        stats = {k: float(rng.exponential(0.2)) for k in STATS}
        weight = float(rng.uniform(0, 1))
        assert _score(stats, weight, 0.0) == _score_before_the_setting(stats, weight)
        latent_only = {k: stats[k] for k in ("latent_mean_abs", "latent_std_abs_err")}
        assert _score(latent_only, weight, 0.0) == _score_before_the_setting(latent_only, weight)


def test_the_tail_term_is_added_with_its_weight() -> None:
    """score = former score + weight x tail mass error."""
    assert _score(STATS, 0.2, 0.5) == pytest.approx(_score_before_the_setting(STATS, 0.2) + 0.5 * 0.4)


def test_a_thinner_tailed_candidate_loses_only_when_the_tails_count() -> None:
    """Two candidates: A slightly better in the bulk, B much better in the tails. Weight 0 picks A; weight 1, B."""
    a = {**STATS, "mean_wasserstein": 0.04, "tail_mass_error": 0.9}
    b = {**STATS, "mean_wasserstein": 0.06, "tail_mass_error": 0.1}
    assert _score(a, 0.2, 0.0) < _score(b, 0.2, 0.0)
    assert _score(b, 0.2, 1.0) < _score(a, 0.2, 1.0)


def test_a_missing_tail_error_with_a_positive_weight_is_an_error() -> None:
    """The tails cannot be ignored silently when they were asked for."""
    with pytest.raises(ValueError, match="score_tail_weight"):
        _score({**STATS, "tail_mass_error": None}, 0.2, 1.0)
    with pytest.raises(ValueError, match="score_tail_weight"):
        _score({"latent_mean_abs": 0.1, "latent_std_abs_err": 0.1}, 0.2, 1.0)


def _write(path: Path, columns: dict[str, np.ndarray], with_types: bool) -> str:
    """A processed-style table (row 0 = types) or a decoded one (no type row).

    Args:
        path (Path): Where to write.
        columns (dict[str, np.ndarray]): Name -> values; "x" is continuous, "g" categorical.
        with_types (bool): Whether to write the type row.

    Returns:
        str: The path.
    """
    df = pd.DataFrame(columns)
    if with_types:
        df = pd.concat([pd.DataFrame([{"x": "continue", "g": "cat"}]), df.astype(object)], ignore_index=True)
    df.to_csv(path, index=False)
    return str(path)


def test_fidelity_stats_measure_the_tails_of_the_decoded_candidate(tmp_path: Path) -> None:
    """A copy of the real table: error 0. A shrunken copy (0.5 x): the tails are thin, the error is positive."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=1000)
    g = rng.integers(0, 3, 1000)
    real = _write(tmp_path / "real.csv", {"x": x, "g": g}, with_types=True)
    same = _write(tmp_path / "same.csv", {"x": x, "g": g}, with_types=False)
    shrunk = _write(tmp_path / "shrunk.csv", {"x": 0.5 * x, "g": g}, with_types=False)
    assert _fidelity_stats(same, real, [0.05])["tail_mass_error"] == 0.0
    assert _fidelity_stats(shrunk, real, [0.05])["tail_mass_error"] > 1.0


# ---------------------------------------------------------------------------
# The denoiser width
# ---------------------------------------------------------------------------


def test_one_width_keeps_the_former_candidates_and_names() -> None:
    """One width: one phase-1 candidate per (steps, timesteps), named as before the width was searched."""
    configs = _phase1_configs({**GRID, "hidden_layers": [[64, 64]]}, FALLBACK, SAMPLING)
    assert [c.name for c in configs] == ["p1_s100_t50"]
    assert configs[0].hidden_layers == [64, 64]


def test_several_widths_give_one_candidate_each() -> None:
    """Three widths: three phase-1 candidates, the width in each name."""
    widths = [[256, 256], [512, 512], [1024, 1024, 1024]]
    configs = _phase1_configs({**GRID, "hidden_layers": widths}, FALLBACK, SAMPLING)
    assert [c.hidden_layers for c in configs] == widths
    assert [c.name for c in configs] == ["p1_s100_t50_h256x256", "p1_s100_t50_h512x512", "p1_s100_t50_h1024x1024x1024"]


def test_phase_3_keeps_the_width_of_the_phase_1_winner() -> None:
    """Every phase-3 candidate trains the chosen width."""
    best = _phase1_configs({**GRID, "hidden_layers": [[512, 512]]}, FALLBACK, SAMPLING)[0]
    assert all(c.hidden_layers == [512, 512] for c in _phase3_configs(best, GRID))


def test_the_width_is_part_of_the_cache_key() -> None:
    """Two candidates that differ only in width are never confused (the cache would reuse a model)."""
    a = DiffusionConfig(name="a", steps=1, lr=1e-3, num_timesteps=5, scheduler="linear", hidden_layers=[64],
                        **SAMPLING)
    b = DiffusionConfig(**{**a.__dict__, "hidden_layers": [128]})
    assert get_config_key(a) != get_config_key(b)


def test_the_run_uses_the_searched_width(capsys: pytest.CaptureFixture[str]) -> None:
    """The final run trains the width of best_phase.json; a result written before the width was searched uses
    the fallback, and says so.

    Args:
        capsys (pytest.CaptureFixture[str]): Captured output (pytest fixture).
    """
    assert searched_hidden_layers({"hidden_layers": [512, 512]}, [1024], "best_phase.json") == [512, 512]
    assert searched_hidden_layers({"steps": 10}, [1024, 1024], "best_phase.json") == [1024, 1024]
    assert "no hidden_layers" in capsys.readouterr().out


@pytest.mark.parametrize("bad", [[], [0, 64], [True], "64", None])
def test_an_invalid_searched_width_is_refused(bad: object) -> None:
    """A search result whose width is not a list of integers >= 1.

    Args:
        bad (object): The invalid width.
    """
    with pytest.raises(ValueError, match="hidden_layers"):
        searched_hidden_layers({"hidden_layers": bad}, [1024], "best_phase.json")


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def _load_with(tmp_path: Path, change) -> str:
    """Load the fixture after a change, and return the problems (empty if it loads).

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
        change (Callable[[dict], None]): Changes the config dict in place.

    Returns:
        str: The problem list ("" if the config loads).
    """
    cfg = yaml.safe_load(FIXTURE.read_text(encoding="utf-8"))
    change(cfg)
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    try:
        load_config(str(path))
    except SystemExit as error:
        return str(error)
    return ""


def test_the_fixture_with_several_widths_and_a_tail_weight_loads(tmp_path: Path) -> None:
    """The settings of a tail-aware search are valid.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    def change(cfg: dict) -> None:
        cfg["diffusion"]["search"]["hidden_layers"] = [[256, 256], [512, 512], [1024, 1024, 1024]]
        cfg["diffusion"].update(score_tail_weight=1.0, score_tail_levels=[0.05, 0.01])
    assert _load_with(tmp_path, change) == ""


@pytest.mark.parametrize("path, value, message", [
    (("search", "hidden_layers"), [256, 256], "diffusion.search.hidden_layers"),
    (("search", "hidden_layers"), [[0, 256]], "diffusion.search.hidden_layers"),
    (("search", "hidden_layers"), [[True]], "diffusion.search.hidden_layers"),
    (("search", "hidden_layers"), [], "diffusion.search.hidden_layers"),
    (("fallback", "hidden_layers"), [[256]], "diffusion.fallback.hidden_layers"),
    (("score_tail_weight",), -1, "diffusion.score_tail_weight"),
    (("score_tail_levels",), [0.6], "diffusion.score_tail_levels"),
    (("score_tail_levels",), [0], "diffusion.score_tail_levels"),
])
def test_invalid_values_are_refused(tmp_path: Path, path: tuple, value: object, message: str) -> None:
    """Widths that are not lists of integers >= 1, a negative weight, tail levels outside (0, 0.5).

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
        path (tuple): The key under diffusion.
        value (object): The invalid value.
        message (str): The key named in the problem.
    """
    def change(cfg: dict) -> None:
        node = cfg["diffusion"]
        for part in path[:-1]:
            node = node[part]
        node[path[-1]] = value
    assert message in _load_with(tmp_path, change)


def test_the_former_width_key_is_unknown(tmp_path: Path) -> None:
    """diffusion.hidden_layers moved to diffusion.search / diffusion.fallback: the old key is refused, not ignored.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    def change(cfg: dict) -> None:
        cfg["diffusion"]["hidden_layers"] = [256, 256]
    assert "diffusion.hidden_layers: unknown key" in _load_with(tmp_path, change)
