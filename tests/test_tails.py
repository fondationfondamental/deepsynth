"""The tail metrics (deepsynth/evaluation/tails.py), the step evaluate_tails and its page, on fake data only."""

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from deepsynth.config import Config, load_config
from deepsynth.evaluation.tails import (bootstrap_ratio_interval, describe, evaluate_tails, findings, ordinal_extremes,
                                        outer_inner_quantiles, quantile_errors, real_tail_share, score_variable,
                                        stage_columns, stage_table, summarize_stage, tail_mass_ratio, tail_scores,
                                        tail_wasserstein, worst_variables)
from deepsynth.experiment import Experiment
from deepsynth.preprocessing.build_dataset import build_dataset
from deepsynth.preprocessing.normal_score import normal_transformer
from deepsynth.report.generate import write_tail_page
from test_pipeline_smoke import N_PATIENTS, _single_input, _tiny_config

FIXTURE = Path(__file__).parent / "fixtures" / "pipeline.config.yaml"
SETTINGS = SimpleNamespace(levels=[0.01, 0.05], quantiles=[0.01, 0.025, 0.05, 0.95, 0.975, 0.99],
                           tail_wasserstein_cut=0.05, bootstrap=200, worst_n=15, seed=0,
                           lost_ratio=0.5, stage_drop=0.1, heavy_ratio=1.2, large_shift=5.0)


def _normal(n: int, seed: int = 0) -> np.ndarray:
    """Standard normal values.

    Args:
        n (int): How many.
        seed (int): The seed.

    Returns:
        np.ndarray: The values.
    """
    return np.random.default_rng(seed).normal(size=n)


def _clipped(values: np.ndarray, low: float = 2, high: float = 98) -> np.ndarray:
    """The values clipped at two of their percentiles, as the preprocessing does.

    Args:
        values (np.ndarray): The values.
        low (float): Lower percentile.
        high (float): Upper percentile.

    Returns:
        np.ndarray: The clipped values.
    """
    return np.clip(values, np.percentile(values, low), np.percentile(values, high))


# ---------------------------------------------------------------------------
# Metrics of one variable
# ---------------------------------------------------------------------------


def test_identical_data_scores_exactly_as_real() -> None:
    """Synthetic = real: every ratio is 1 and inside its interval, every error and distance is 0."""
    r = _normal(5000)
    v = score_variable(r, r.copy(), SETTINGS, (0, 0))
    for side in ("upper", "lower"):
        for level in ("0.01", "0.05"):
            assert v["tail_mass"][side][level]["ratio"] == 1.0
            assert v["tail_mass"][side][level]["inside"] is True
        assert v["tail_wasserstein"][side] == 0.0
    assert all(e == 0.0 for e in v["quantile_error"].values())
    assert v["thin_tailed"] is False


def test_data_clipped_at_p2_p98_has_no_1_percent_tail() -> None:
    """Synthetic = real clipped at p2/p98: the 1 % ratios are 0, the variable is thin-tailed, the extreme
    quantiles are too short (negative error at p99, positive at p1)."""
    r = _normal(5000)
    v = score_variable(r, _clipped(r), SETTINGS, (0, 0))
    assert v["tail_mass"]["upper"]["0.01"]["ratio"] == 0.0
    assert v["tail_mass"]["lower"]["0.01"]["ratio"] == 0.0
    assert v["thin_tailed"] is True
    assert v["quantile_error"]["0.99"] < 0 < v["quantile_error"]["0.01"]
    assert v["tail_wasserstein"]["upper"] > 0 and v["tail_wasserstein"]["lower"] > 0


def test_heavier_tails_give_ratios_above_one() -> None:
    """Student-t synthetic values (same variance) against normal real values: more mass beyond p99 and p1."""
    r = _normal(20000)
    s = np.random.default_rng(1).standard_t(3, size=20000) / np.sqrt(3)
    assert tail_mass_ratio(r, s, 0.01, "upper") > 1
    assert tail_mass_ratio(r, s, 0.01, "lower") > 1


def test_ties_do_not_lower_the_ratio_of_identical_data() -> None:
    """A count with many ties (Poisson): identical data still gives exactly 1, at every level."""
    r = np.random.default_rng(0).poisson(10, 3000).astype(float)
    assert real_tail_share(r, 0.01, "upper") < 0.01          # the ties: fewer than 1 % strictly above p99
    for level in (0.01, 0.05):
        for side in ("upper", "lower"):
            assert tail_mass_ratio(r, r.copy(), level, side) == 1.0


def test_a_tail_made_only_of_ties_has_no_ratio() -> None:
    """The top 5 % all at the scale maximum: no real value above p99, so the ratio and its interval are
    undefined (None), and the variable is not flagged thin-tailed for it."""
    r = np.r_[np.arange(95.0), np.full(5, 100.0)]
    assert tail_mass_ratio(r, r.copy(), 0.01, "upper") is None
    assert bootstrap_ratio_interval(r, 100, 0.01, "upper", 50, np.random.default_rng(0)) is None
    v = score_variable(r, r.copy(), SETTINGS, (0, 0))
    assert v["tail_mass"]["upper"]["0.01"] == {"ratio": None, "ci": None, "inside": None}
    assert v["thin_tailed"] is False


def test_a_hair_below_a_tied_threshold_is_not_beyond_it() -> None:
    """3 patients below 41, 10 at exactly 41 (the real p5): a synthetic copy where 41 comes back a hair below
    (40.999996) gives a ratio of 1, not 13/3 = 4.3."""
    r = np.r_[[38.0, 39.0, 40.0], np.full(10, 41.0), np.arange(42.0, 129.0)]
    assert np.quantile(r, 0.05) == 41.0 and real_tail_share(r, 0.05, "lower") == pytest.approx(0.03)
    s = np.where(r == 41.0, 41.0 * (1 - 1e-7), r)
    assert tail_mass_ratio(r, s, 0.05, "lower") == pytest.approx(1.0)


def test_a_value_clearly_beyond_still_counts() -> None:
    """Moving the 10 tied patients down by 0.01 (far more than the tolerance): they count, the ratio is 13/3."""
    r = np.r_[[38.0, 39.0, 40.0], np.full(10, 41.0), np.arange(42.0, 129.0)]
    s = np.where(r == 41.0, 40.99, r)
    assert tail_mass_ratio(r, s, 0.05, "lower") == pytest.approx(13 / 3)


def test_float32_rounding_of_a_large_value_with_a_small_spread_gives_one() -> None:
    """Values near 2000 with std 3, read back at float32 precision (as build_dataset stores them): every ratio
    is 1. The rounding here exceeds 1e-5 x std, so the term in |threshold| is what makes it pass."""
    r = np.round(2000 + 3 * _normal(5000), 1)
    s = r.astype(np.float32).astype(np.float64)
    assert np.max(np.abs(s - r)) > 1e-5 * np.std(r)
    for level in (0.01, 0.05):
        for side in ("upper", "lower"):
            assert tail_mass_ratio(r, s, level, side) == pytest.approx(1.0)


def test_a_constant_real_column_has_no_ratio_and_does_not_fail() -> None:
    """std 0: the tolerance is the term in |threshold| only; no value is beyond, so the ratio is None."""
    assert tail_mass_ratio(np.full(50, 7.0), _normal(50), 0.05, "upper") is None


@pytest.mark.parametrize("method", ["mid_rank", "sklearn_quantile"])
def test_real_values_through_scores_and_back_give_ratios_of_one(method: str) -> None:
    """A floor column, a count with ties and a continuous column, stored as float32 like build_dataset, turned
    into normal scores and back: every tail ratio against the float64 real values is 1.00.

    Args:
        method (str): The normal score (preprocessing.normal_score).
    """
    rng = np.random.default_rng(0)
    columns = {
        "floor": np.r_[np.zeros(130), rng.integers(1, 5, size=370)].astype(float),
        "count": rng.poisson(10, 500).astype(float),
        "continuous": np.round(rng.gamma(2.0, 0.37, size=500), 3),
    }
    for name, real in columns.items():
        stored = real.astype(np.float32).reshape(-1, 1)
        transformer = normal_transformer(method, 1000, 0, len(real))
        back = transformer.inverse_transform(transformer.fit_transform(stored)).ravel().astype(np.float64)
        for level in (0.01, 0.05):
            for side in ("upper", "lower"):
                ratio = tail_mass_ratio(real, back, level, side)
                assert ratio is None or ratio == pytest.approx(1.0, abs=0.005), (name, level, side, ratio)


def test_a_real_iqr_of_zero_gives_no_quantile_error() -> None:
    """Most patients at 0 (IQR 0): the quantile errors are undefined (None), not a division by zero."""
    r = np.r_[np.zeros(90), np.arange(1.0, 11.0)]
    assert quantile_errors(r, r + 1, [0.01, 0.99]) == {"0.01": None, "0.99": None}


def test_a_constant_real_variable_gives_no_tail_wasserstein() -> None:
    """All real values equal (std 0): the tail Wasserstein is undefined (None)."""
    assert tail_wasserstein(np.ones(50), _normal(50), 0.05, "upper") is None


def test_the_quantile_error_is_in_real_iqrs() -> None:
    """A synthetic copy shifted by one real IQR has an error of +1 at every quantile."""
    r = _normal(4000)
    iqr = np.subtract(*np.quantile(r, [0.75, 0.25]))
    errors = quantile_errors(r, r + iqr, [0.01, 0.5, 0.99])
    assert all(e == pytest.approx(1.0) for e in errors.values())


@pytest.mark.parametrize("call", [
    lambda: tail_mass_ratio(np.array([]), _normal(10), 0.01, "upper"),
    lambda: tail_mass_ratio(_normal(10), np.array([]), 0.01, "upper"),
    lambda: tail_mass_ratio(np.array([1.0, np.nan]), _normal(10), 0.01, "upper"),
    lambda: tail_mass_ratio(_normal(10), _normal(10), 0.01, "middle"),
    lambda: tail_mass_ratio(_normal(10), _normal(10), 0.6, "upper"),
    lambda: tail_mass_ratio(_normal(10), _normal(10), 0.0, "lower"),
    lambda: tail_wasserstein(_normal(10), _normal(10), 0.0, "upper"),
    lambda: tail_wasserstein(_normal(10), _normal(10), 0.05, "left"),
    lambda: bootstrap_ratio_interval(_normal(10), 0, 0.01, "upper", 10, np.random.default_rng(0)),
    lambda: bootstrap_ratio_interval(_normal(10), 10, 0.01, "upper", 0, np.random.default_rng(0)),
    lambda: quantile_errors(np.array([]), _normal(10), [0.01]),
], ids=["empty real", "empty synthetic", "nan", "bad side", "level too high", "level zero", "cut zero",
        "wasserstein bad side", "bootstrap n 0", "bootstrap 0 samples", "quantile empty"])
def test_invalid_input_is_refused(call) -> None:
    """Empty or non-finite arrays, unknown sides and levels outside (0, 0.5) raise a ValueError.

    Args:
        call (Callable): The call that must fail.
    """
    with pytest.raises(ValueError):
        call()


def test_the_bootstrap_interval_is_seeded_and_holds_one() -> None:
    """The same seed gives the same interval; for real data of the same size, 1 is inside it."""
    r = _normal(2000)
    first = bootstrap_ratio_interval(r, 2000, 0.01, "upper", 200, np.random.default_rng(7))
    assert first == bootstrap_ratio_interval(r, 2000, 0.01, "upper", 200, np.random.default_rng(7))
    assert first[0] < 1 < first[1]


def test_the_interval_narrows_with_more_synthetic_rows() -> None:
    """More synthetic rows: a narrower noise floor."""
    r = _normal(5000)
    small = bootstrap_ratio_interval(r, 200, 0.05, "upper", 500, np.random.default_rng(0))
    large = bootstrap_ratio_interval(r, 5000, 0.05, "upper", 500, np.random.default_rng(0))
    assert large[1] - large[0] < small[1] - small[0]


# ---------------------------------------------------------------------------
# Ordinal extremes
# ---------------------------------------------------------------------------


def test_ordinal_extremes_of_identical_levels_are_one() -> None:
    """Same level codes: the lowest and highest level ratios are 1, inside their interval."""
    codes = np.random.default_rng(0).integers(0, 5, 2000).astype(float)
    out = ordinal_extremes(codes, codes.copy(), 200, np.random.default_rng(0))
    assert out["lowest"]["ratio"] == 1.0 and out["highest"]["ratio"] == 1.0
    assert out["lowest"]["inside"] and out["highest"]["inside"]


def test_a_missing_highest_level_is_flagged() -> None:
    """The synthetic data never draws the highest level: its ratio is 0, outside the interval."""
    real = np.random.default_rng(0).integers(0, 5, 2000).astype(float)
    synth = np.minimum(real, 3)
    out = ordinal_extremes(real, synth, 200, np.random.default_rng(0))
    assert out["highest"]["ratio"] == 0.0 and out["highest"]["inside"] is False
    assert out["lowest"]["ratio"] == 1.0


# ---------------------------------------------------------------------------
# All stages
# ---------------------------------------------------------------------------


def _frames(n: int = 3000) -> tuple[pd.DataFrame, list[tuple[str, str, pd.DataFrame]], pd.DataFrame, pd.DataFrame]:
    """Fake inputs of tail_scores: real values, two stages (clipped, then a copy), ordinal codes.

    Args:
        n (int): Number of patients.

    Returns:
        tuple: raw, stages, real ordinal codes, synthetic ordinal codes.
    """
    rng = np.random.default_rng(0)
    raw = pd.DataFrame({"age": rng.normal(40, 10, n), "dose": rng.lognormal(3, 0.5, n), "score": rng.normal(0, 1, n)})
    clipped = raw.apply(lambda c: pd.Series(_clipped(c.to_numpy())))
    stages = [("Preprocessing (real, clipped)", "processed/dataset.csv", clipped),
              ("Final synthetic data", "diffusion/synthetic_data_full.csv", raw.copy())]
    ordinal = pd.DataFrame({"grade": rng.integers(0, 4, n).astype(float)})
    return raw, stages, ordinal, ordinal.copy()


def test_tail_scores_hold_every_stage_and_the_worst_variables() -> None:
    """One entry per stage with its summary; the clipped stage is thin-tailed everywhere, the copy nowhere;
    the worst variables have their QQ points on the p1-p99 grid."""
    raw, stages, real_ord, synth_ord = _frames()
    scores = tail_scores(raw, stages, real_ord, synth_ord, SETTINGS)
    assert [s["stage"] for s in scores["stages"]] == [label for label, _, _ in stages]
    clipped, final = scores["stages"][0]["summary"], scores["stages"][1]["summary"]
    assert clipped["thin_tailed"] == 3 and clipped["mean_ratio"]["upper"]["0.01"] == 0.0
    assert final["thin_tailed"] == 0 and final["mean_ratio"]["upper"]["0.01"] == 1.0
    assert final["share_inside"]["lower"]["0.05"] == 1.0
    assert scores["worst"]["variables"] == sorted(scores["worst"]["variables"])   # all ratios 1: by name
    assert len(scores["worst"]["grid"]) == 99 and scores["worst"]["grid"][0] == 0.01
    assert scores["ordinal"]["columns"] == 1 and scores["ordinal"]["mean_ratio"]["highest"] == 1.0
    assert "Preprocessing (real, clipped)" in describe(scores)


def test_missing_values_are_ignored() -> None:
    """Rows with missing values (in the real data and in a stage) do not change the scores."""
    raw, stages, real_ord, synth_ord = _frames(2000)
    holes = pd.DataFrame(np.nan, index=range(50), columns=raw.columns)
    with_holes = [(label, name, pd.concat([t, holes], ignore_index=True)) for label, name, t in stages]
    a = tail_scores(raw, stages, real_ord, synth_ord, SETTINGS)
    b = tail_scores(pd.concat([raw, holes], ignore_index=True), with_holes, real_ord, synth_ord, SETTINGS)
    assert [s["variables"] for s in a["stages"]] == [s["variables"] for s in b["stages"]]


def test_a_column_with_no_value_is_named() -> None:
    """A stage column that is entirely missing stops the step with a message naming the table and column."""
    raw, stages, real_ord, synth_ord = _frames(500)
    stages[1][2]["dose"] = np.nan
    with pytest.raises(ValueError, match="synthetic_data_full.csv, column 'dose'"):
        tail_scores(raw, stages, real_ord, synth_ord, SETTINGS)


def test_a_stage_without_a_continuous_column_is_refused() -> None:
    """A stage table that lacks a continuous column stops the step, naming the column."""
    raw, stages, real_ord, synth_ord = _frames(500)
    stages[0] = (stages[0][0], stages[0][1], stages[0][2].drop(columns="score"))
    with pytest.raises(ValueError, match="score"):
        tail_scores(raw, stages, real_ord, synth_ord, SETTINGS)


def _numbers(node: object) -> list[float]:
    """Every number of a JSON-like structure.

    Args:
        node (object): A dict, list or value.

    Returns:
        list[float]: The numbers (booleans left out).
    """
    if isinstance(node, dict):
        return [x for v in node.values() for x in _numbers(v)]
    if isinstance(node, list):
        return [x for v in node for x in _numbers(v)]
    return [float(node)] if isinstance(node, (int, float)) and not isinstance(node, bool) else []


def test_the_scores_never_hold_a_real_minimum_or_maximum() -> None:
    """No saved number equals the real min or max of a variable, and the QQ real quantiles stay within p1-p99."""
    raw, stages, real_ord, synth_ord = _frames()
    scores = json.loads(json.dumps(tail_scores(raw, stages, real_ord, synth_ord, SETTINGS)))
    numbers = set(_numbers(scores))
    for col in raw.columns:
        assert float(raw[col].min()) not in numbers and float(raw[col].max()) not in numbers
    for col, qq in scores["worst"]["qq"].items():
        p1, p99 = np.quantile(raw[col], [0.01, 0.99])
        assert p1 - 1e-9 <= min(qq["real"]) and max(qq["real"]) <= p99 + 1e-9


def test_worst_variables_are_the_lowest_ratios_first_and_capped() -> None:
    """Sorted by their lowest ratio at the smallest level; undefined ratios left out; at most worst_n."""
    def var(upper: float | None, lower: float | None) -> dict:
        return {"tail_mass": {"upper": {"0.01": {"ratio": upper}}, "lower": {"0.01": {"ratio": lower}}}}

    variables = {"a": var(0.9, 0.5), "b": var(0.1, 1.2), "c": var(None, None), "d": var(1.0, None)}
    settings = SimpleNamespace(levels=[0.05, 0.01], worst_n=2)
    assert worst_variables(variables, settings) == ["b", "a"]


def test_outer_and_inner_quantile_pairs() -> None:
    """The outer pair is p1/p99, the inner pair p5/p95 for the default quantiles."""
    assert outer_inner_quantiles(SETTINGS.quantiles) == (["0.01", "0.99"], ["0.05", "0.95"])


def test_the_page_shows_the_scores_and_escapes_names(tmp_path: Path) -> None:
    """The standalone page has the section, the stage labels and the variable names as text, not HTML.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    raw, stages, real_ord, synth_ord = _frames(500)
    raw = raw.rename(columns={"age": "a<b>"})
    stages = [(label, name, t.rename(columns={"age": "a<b>"})) for label, name, t in stages]
    page = Path(write_tail_page(tail_scores(raw, stages, real_ord, synth_ord, SETTINGS),
                                str(tmp_path / "tails.html"), "T & T")).read_text(encoding="utf-8")
    assert '<section id="tails">' in page and "Preprocessing (real, clipped)" in page
    assert "a&lt;b&gt;" in page and "<b>" not in page.split('<section id="tails">')[1] and "T &amp; T" in page


def test_the_summary_uses_the_median_of_the_distances() -> None:
    """One variable with a huge quantile error (almost no real spread) does not drive the stage summary."""
    raw, stages, real_ord, synth_ord = _frames(2000)
    variables = tail_scores(raw, stages, real_ord, synth_ord, SETTINGS)["stages"][1]["variables"]
    variables["dose"]["quantile_error"]["0.99"] = -118.0
    summary = summarize_stage(variables, SETTINGS)
    others = [abs(v["quantile_error"]["0.99"]) for name, v in variables.items() if name != "dose"]
    assert summary["median_abs_quantile_error"]["0.99"] == pytest.approx(float(np.median(others + [118.0])))
    assert summary["median_abs_quantile_error"]["0.99"] < 1


def test_every_column_of_the_stage_table_has_a_reading_hint() -> None:
    """The per-stage table has exactly the columns of stage_columns, each with a non-empty hint."""
    raw, stages, real_ord, synth_ord = _frames(500)
    scores = tail_scores(raw, stages, real_ord, synth_ord, SETTINGS)
    columns = stage_columns(scores)
    assert list(stage_table(scores).columns) == list(columns)
    assert all(hint for hint in columns.values())
    assert "Top 1%: synthetic ÷ real" in columns and "Variables with cut tails (of 3)" in columns


def test_the_sentences_name_the_clip_and_the_stage_that_loses_the_tails() -> None:
    """Clipped data in the first row: the sentence names the clip; the drop of the outer 5% is placed at the
    stage where it happens; a variable with a huge shift is named."""
    raw, stages, real_ord, synth_ord = _frames()
    shrunk = raw.apply(lambda c: (c - c.mean()) * 0.6 + c.mean())        # the last stage pulls everything inward
    stages = [stages[0], ("With fusion", "joint_latents/reconstructed_joint.csv", raw.copy()),
              ("Final synthetic data", "diffusion/synthetic_data_full.csv", shrunk)]
    scores = tail_scores(raw, stages, real_ord, synth_ord, SETTINGS)
    scores["clip_percentiles"] = [2.0, 98.0]
    scores["stages"][-1]["variables"]["dose"]["quantile_error"]["0.95"] = -118.7
    text = " ".join(findings(scores))
    assert "already lost at preprocessing (clip at p2 / p98)" in text
    assert "lost mostly at the stage 'Final synthetic data'" in text and "from 1.00 ('With fusion')" in text
    assert "dose (-118.7 at p95; real middle-50% range = " in text
    assert "almost no spread" not in text                               # a measured fact, no guessed cause
    assert findings(scores)[0] in describe(scores)


def test_the_sentences_follow_the_thresholds_of_the_config() -> None:
    """The same scores give other sentences when the thresholds change: nothing about the data is fixed in the code."""
    raw, stages, real_ord, synth_ord = _frames()
    scores = tail_scores(raw, stages, real_ord, synth_ord, SETTINGS)
    scores["stages"][-1]["variables"]["dose"]["quantile_error"]["0.95"] = -7.0
    assert any("dose (-7.0 at p95" in x for x in findings(scores))
    assert any("already lost at preprocessing" in x for x in findings(scores))
    scores["settings"].update(large_shift=10.0, lost_ratio=0.0)
    assert not any("Very large shifts" in x or "already lost" in x for x in findings(scores))
    scores["settings"]["heavy_ratio"] = 0.5                       # final 5% ratio 1.0 is now "too many"
    assert any("too many extreme patients" in x for x in findings(scores))


def test_a_variable_is_named_once_with_its_largest_shift() -> None:
    """A variable over the threshold at several quantiles is named once, with its largest shift."""
    raw, stages, real_ord, synth_ord = _frames()
    scores = tail_scores(raw, stages, real_ord, synth_ord, SETTINGS)
    errors = scores["stages"][-1]["variables"]["age"]["quantile_error"]
    errors.update({"0.95": 6.0, "0.99": -9.0})
    sentence = next(x for x in findings(scores) if "Very large shifts" in x)
    assert sentence.count("age (") == 1 and "age (-9.0 at p99" in sentence


def test_no_sentence_about_a_loss_when_every_stage_keeps_the_tails() -> None:
    """Every stage a copy of the real data: no loss is reported, and no variable has cut tails."""
    raw, _, real_ord, synth_ord = _frames()
    stages = [("A", "a.csv", raw.copy()), ("B", "b.csv", raw.copy())]
    text = " ".join(findings(tail_scores(raw, stages, real_ord, synth_ord, SETTINGS)))
    assert "already lost" not in text and "lost mostly" not in text
    assert "No stage loses much" in text and "0 of 3 variables have cut tails" in text


# ---------------------------------------------------------------------------
# The step, on a fake experiment
# ---------------------------------------------------------------------------


@pytest.fixture
def built(tmp_path: Path) -> tuple[Config, Experiment]:
    """A fake input, its processed dataset (build_dataset), and stage tables that are copies of it.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).

    Returns:
        tuple[Config, Experiment]: The config and the experiment.
    """
    config = tmp_path / "fake.config.yaml"
    _tiny_config(config, _single_input(tmp_path))
    cfg = load_config(str(config))
    experiment = Experiment(tmp_path / "experiment")
    experiment.create()
    build_dataset(cfg, experiment)
    processed = pd.read_csv(experiment.dataset_csv, low_memory=False).drop(columns=cfg.input.patient_id_name)
    with open(experiment.metadata_json, encoding="utf-8") as f:
        continuous = json.load(f)["continuous_cols"]
    processed[continuous].to_csv(experiment.vae_cont_reconstructed, index=False)
    for path in (experiment.baseline_reconstructed, experiment.joint_reconstructed, experiment.synthetic_csv):
        processed.to_csv(path, index=False)
    return cfg, experiment


def test_evaluate_tails_writes_the_scores_and_the_page(built: tuple[Config, Experiment]) -> None:
    """The step saves tail_scores.json and tail_report.html; every stage is a copy of the clipped data, so
    all five have the same summary.

    Args:
        built (tuple[Config, Experiment]): The fake experiment.
    """
    cfg, experiment = built
    evaluate_tails(cfg, experiment)
    with open(experiment.tail_scores, encoding="utf-8") as f:
        scores = json.load(f)
    assert scores["real_rows"] == N_PATIENTS
    assert [s["table"] for s in scores["stages"]] == [
        "processed/dataset.csv", "vae_continue/reconstructed_cont.csv",
        "joint_latents_nocross/reconstructed_nocross.csv", "joint_latents/reconstructed_joint.csv",
        "diffusion/synthetic_data_full.csv"]
    summaries = [s["summary"] for s in scores["stages"]]
    # the final table has no tail recall (its rows are not the real patients); every other score is the same
    paired, final = summaries[:-1], summaries[-1]
    assert all(s == paired[0] for s in paired)
    assert {k: v for k, v in paired[0].items() if k not in ("mean_recall", "median_shrinkage")} == final
    assert "mean_recall" not in final and "recall" not in next(iter(scores["stages"][-1]["variables"].values()))
    assert summaries[0]["mean_ratio"]["upper"]["0.01"] == 0.0      # the p2/p98 clip of the fake data
    assert '<section id="tails">' in Path(experiment.tail_report_html).read_text(encoding="utf-8")


def test_evaluate_tails_refuses_an_input_that_changed(built: tuple[Config, Experiment]) -> None:
    """If the processed dataset no longer has the patients of the input, the step stops and says so.

    Args:
        built (tuple[Config, Experiment]): The fake experiment.
    """
    cfg, experiment = built
    processed = pd.read_csv(experiment.dataset_csv, low_memory=False)
    processed.iloc[:-1].to_csv(experiment.dataset_csv, index=False)      # one patient less
    with pytest.raises(ValueError, match="patients"):
        evaluate_tails(cfg, experiment)
    assert not Path(experiment.tail_scores).exists()


def test_evaluate_tails_refuses_other_continuous_columns(built: tuple[Config, Experiment]) -> None:
    """If metadata.json names other continuous columns than the input gives, the step stops and says so.

    Args:
        built (tuple[Config, Experiment]): The fake experiment.
    """
    cfg, experiment = built
    with open(experiment.metadata_json, encoding="utf-8") as f:
        meta = json.load(f)
    meta["continuous_cols"] = meta["continuous_cols"][::-1]
    with open(experiment.metadata_json, "w", encoding="utf-8") as f:
        json.dump(meta, f)
    with pytest.raises(ValueError, match="continuous columns"):
        evaluate_tails(cfg, experiment)


def test_a_missing_stage_table_is_named_with_its_step(built: tuple[Config, Experiment]) -> None:
    """Without the continuous VAE table, the step stops and names the step that writes it.

    Args:
        built (tuple[Config, Experiment]): The fake experiment.
    """
    cfg, experiment = built
    Path(experiment.vae_cont_reconstructed).unlink()
    with pytest.raises(FileNotFoundError, match="check_continuous_vae"):
        evaluate_tails(cfg, experiment)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("override, problem", [
    ("tails.levels=[0.6]", "tails.levels"),
    ("tails.levels=[]", "tails.levels"),
    ("tails.levels=[0]", "tails.levels"),
    ("tails.quantiles=[0.001, 0.99]", "tails.quantiles"),
    ("tails.quantiles=[0.01, 0.999]", "tails.quantiles"),
    ("tails.tail_wasserstein_cut=0", "tails.tail_wasserstein_cut"),
    ("tails.tail_wasserstein_cut=0.6", "tails.tail_wasserstein_cut"),
    ("tails.bootstrap=0", "tails.bootstrap"),
    ("tails.worst_n=0", "tails.worst_n"),
    ("tails.seed=-1", "tails.seed"),
    ("tails.lost_ratio=0", "tails.lost_ratio"),
    ("tails.lost_ratio=1.5", "tails.lost_ratio"),
    ("tails.stage_drop=0", "tails.stage_drop"),
    ("tails.heavy_ratio=1", "tails.heavy_ratio"),
    ("tails.large_shift=0", "tails.large_shift"),
])
def test_invalid_tail_settings_are_refused(override: str, problem: str) -> None:
    """An invalid tails setting stops the config with a message naming it.

    Args:
        override (str): A --set override.
        problem (str): The key the message must name.
    """
    with pytest.raises(SystemExit, match=problem):
        load_config(str(FIXTURE), [override])


def test_the_tails_section_is_required(tmp_path: Path) -> None:
    """A config without the tails section is refused (every key is required).

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    raw = yaml.safe_load(FIXTURE.read_text(encoding="utf-8"))
    del raw["tails"]
    path = tmp_path / "no_tails.config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(SystemExit, match="tails.levels"):
        load_config(str(path))
