"""The normal score of continuous columns (preprocessing.normal_score) and the +-5.2 diagnostic, on fake data only."""

import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from sklearn.preprocessing import QuantileTransformer

from deepsynth.analysis.bound_counts import (HIST_EDGES, SKLEARN_BOUND, affected, bound_counts, bound_counts_table,
                                             bound_shares, column_arrays, histograms, mid_rank_max, score_histogram,
                                             sentences, write_page)
from deepsynth.config import load_config
from deepsynth.experiment import Experiment
from deepsynth.preprocessing.build_dataset import build_dataset, clip_continuous, load_raw_continuous
from deepsynth.preprocessing.decode_dataset import inverse_quantile
from deepsynth.preprocessing.normal_score import (MidRankNormalTransformer, choose_normal_score, describe_choices,
                                                  normal_transformer, share_at_bound)
from deepsynth.report.generate import _normal_scores_section_html
from test_pipeline_smoke import (N_PATIENTS, ROOT, _fake_columns, _single_input, _tables_input, _tiny_config,
                                 _write_csv)


def _col(values: list[float] | np.ndarray) -> np.ndarray:
    """Values as one column of shape (n, 1).

    Args:
        values (list[float] | np.ndarray): The values.

    Returns:
        np.ndarray: Shape (n, 1).
    """
    return np.asarray(values, dtype=np.float64).reshape(-1, 1)


# ---- MidRankNormalTransformer ----------------------------------------------------------------------

def test_scores_increase_with_the_values_and_come_back() -> None:
    """Scores are strictly increasing in the values; inverse(transform(x)) gives the training values back."""
    x = np.random.default_rng(0).gamma(2.0, 10.0, size=263)
    qt = MidRankNormalTransformer()
    z = qt.fit_transform(_col(x)).ravel()
    order = np.argsort(x)
    assert np.all(np.diff(z[order]) > 0)
    np.testing.assert_array_equal(qt.inverse_transform(z.reshape(-1, 1)).ravel(), x)     # exactly, not almost


def test_the_extreme_of_n_distinct_values_is_at_the_mid_rank_quantile() -> None:
    """n distinct values: the largest gets Phi^-1(1 - 0.5/n), the next Phi^-1(1 - 1.5/n); 263 -> 2.89 and 2.53."""
    x = np.arange(263, dtype=float)
    z = MidRankNormalTransformer().fit_transform(_col(x)).ravel()
    assert z[-1] == pytest.approx(norm.ppf(1 - 0.5 / 263)) and z[-1] == pytest.approx(2.89, abs=0.01)
    assert z[-2] == pytest.approx(2.53, abs=0.01)
    assert z[0] == pytest.approx(-z[-1])                    # symmetric


def test_tied_values_share_one_score_next_to_their_neighbours() -> None:
    """Rows on a clip value (ties) share the score of their mid-rank, not an isolated +-5.2."""
    x = np.r_[np.full(5, -1.0), np.linspace(0, 1, 90), np.full(5, 2.0)]    # 5 % on each "clip" value
    z = MidRankNormalTransformer().fit_transform(_col(x)).ravel()
    assert len(set(z[:5])) == 1 and len(set(z[-5:])) == 1
    assert z[-1] == pytest.approx(norm.ppf(1 - 2.5 / 100))
    assert z[-1] - z[-6] < 0.5                              # close to the largest untied value


def test_a_floor_level_gets_the_score_of_its_mid_rank() -> None:
    """A Likert-like column with 25 % of its rows on the lowest level: they score Phi^-1(0.125) = -1.15, not -5.2."""
    x = np.repeat([0.0, 1.0, 2.0, 3.0, 4.0], [25, 30, 20, 15, 10])
    z = MidRankNormalTransformer().fit_transform(_col(x)).ravel()
    np.testing.assert_allclose(z[x == 0], norm.ppf(0.125))
    assert z.max() == pytest.approx(norm.ppf(1 - 0.05))


def test_a_constant_column_scores_zero_and_two_values_two_points() -> None:
    """One distinct value: score 0, never +-5.2. Two values 50/50: +-Phi^-1(0.75) = +-0.674."""
    assert np.all(MidRankNormalTransformer().fit_transform(_col(np.full(20, 3.0))) == 0)
    z = MidRankNormalTransformer().fit_transform(_col([1.0, 2.0] * 10)).ravel()
    np.testing.assert_allclose(sorted(set(z)), [-norm.ppf(0.75), norm.ppf(0.75)])


def test_a_constant_column_comes_back_to_its_value() -> None:
    """One distinct value: every score maps back to it."""
    qt = MidRankNormalTransformer().fit(_col(np.full(10, 7.5)))
    assert np.all(qt.inverse_transform(_col([-3.0, 0.0, 4.0])) == 7.5)


def test_values_between_and_outside_the_training_range() -> None:
    """transform: linear interpolation between two training values, the nearest end outside.
    inverse_transform: never leaves the observed range, even for infinite scores."""
    qt = MidRankNormalTransformer().fit(_col([0.0, 10.0, 20.0]))
    z = qt.transform(_col([5.0, -100.0, 100.0])).ravel()
    assert z[0] == pytest.approx(norm.ppf(1 / 6) / 2)      # halfway between Phi^-1(1/6) (for 0) and 0 (for 10)
    assert z[1] == pytest.approx(norm.ppf(1 / 6)) and z[2] == pytest.approx(norm.ppf(5 / 6))
    back = qt.inverse_transform(_col([-9.0, 9.0, -np.inf, np.inf])).ravel()
    assert back.tolist() == [0.0, 20.0, 0.0, 20.0]


def test_a_score_between_two_levels_gives_the_level_whose_ranks_hold_it() -> None:
    """26 patients at 0, 4 at 1, 70 at 2: 0 owns the ranks 0-26 %, 1 owns 26-30 %. A score of -0.85 (rank 19.8 %)
    gives 0, where linear interpolation gave 0.51; a score at rank 28 % gives 1. Only training values come out."""
    qt = MidRankNormalTransformer().fit(_col(np.repeat([0.0, 1.0, 2.0], [26, 4, 70])))
    back = qt.inverse_transform(_col([-0.85, norm.ppf(0.28), norm.ppf(0.5)])).ravel()
    assert back.tolist() == [0.0, 1.0, 2.0]


@pytest.mark.parametrize("floor", [0.26, 0.98])
def test_random_scores_give_back_the_floor_share(floor: float) -> None:
    """200,000 standard normal scores on a column with a floor of 26 % (or one value at 98 %): that share of them
    comes back at the floor, within 1 point, and every output is a training value.

    Args:
        floor (float): The share of the rows on the lowest value.
    """
    n_floor = int(round(100 * floor))
    rest = np.linspace(1.0, 5.0, 100 - n_floor)
    qt = MidRankNormalTransformer().fit(_col(np.r_[np.zeros(n_floor), rest]))
    back = qt.inverse_transform(_col(np.random.default_rng(0).standard_normal(200_000))).ravel()
    assert np.mean(back == 0.0) == pytest.approx(floor, abs=0.01)
    assert np.isin(back, np.r_[0.0, rest]).all()


def test_a_transformer_saved_before_the_fix_converts_like_a_new_one() -> None:
    """A transformer pickled by an earlier run holds only values_ and scores_: it gives the same values back."""
    x = _col(np.repeat([0.0, 1.0, 2.0, 3.0], [40, 25, 20, 15]))
    new = MidRankNormalTransformer().fit(x)
    old = MidRankNormalTransformer()
    old.__dict__.update({"values_": new.values_.copy(), "scores_": new.scores_.copy()})
    old = pickle.loads(pickle.dumps(old))
    z = _col(np.random.default_rng(2).standard_normal(1000))
    np.testing.assert_array_equal(old.inverse_transform(z), new.inverse_transform(z))


def test_integers_stay_integers() -> None:
    """A column of whole numbers comes back as whole numbers, whatever the scores."""
    qt = MidRankNormalTransformer().fit(_col(np.random.default_rng(3).integers(0, 7, size=150)))
    back = qt.inverse_transform(_col(np.random.default_rng(4).normal(0, 2, size=5000))).ravel()
    assert np.array_equal(back, np.round(back))


def test_missing_values_stay_missing() -> None:
    """NaN in transform and inverse_transform stays NaN; the other values are mapped."""
    qt = MidRankNormalTransformer().fit(_col([1.0, 2.0, 3.0]))
    z = qt.transform(_col([np.nan, 2.0])).ravel()
    assert np.isnan(z[0]) and z[1] == 0.0
    assert np.isnan(qt.inverse_transform(_col([np.nan])).ravel()[0])


def test_a_pickled_transformer_gives_the_same_scores() -> None:
    """Saved and loaded (as in quantile_transformers.pkl): the same scores and values."""
    x = _col(np.random.default_rng(1).normal(size=50))
    qt = MidRankNormalTransformer().fit(x)
    again = pickle.loads(pickle.dumps(qt))
    np.testing.assert_array_equal(again.transform(x), qt.transform(x))
    np.testing.assert_array_equal(again.inverse_transform(_col([0.3])), qt.inverse_transform(_col([0.3])))


@pytest.mark.parametrize("x", [np.array([[1.0, np.nan]]).T, np.empty((0, 1)), np.ones((4, 2)), np.ones(4),
                               _col([1.0, np.inf])],
                         ids=["nan", "empty", "two columns", "1-D", "infinite"])
def test_invalid_training_values_are_refused(x: np.ndarray) -> None:
    """fit refuses missing or infinite values, no value, and anything but one column.

    Args:
        x (np.ndarray): The invalid values.
    """
    with pytest.raises(ValueError):
        MidRankNormalTransformer().fit(x)


def test_an_unfitted_transformer_is_refused() -> None:
    """transform or inverse_transform before fit: a ValueError that says to fit first."""
    with pytest.raises(ValueError, match="fit"):
        MidRankNormalTransformer().transform(_col([1.0]))
    with pytest.raises(ValueError, match="fit"):
        MidRankNormalTransformer().inverse_transform(_col([1.0]))


# ---- the switch ------------------------------------------------------------------------------------

def test_sklearn_quantile_builds_todays_transformer() -> None:
    """sklearn_quantile: the same QuantileTransformer as before the switch (quantiles capped at the rows)."""
    qt = normal_transformer("sklearn_quantile", 1000, 42, 263)
    assert isinstance(qt, QuantileTransformer)
    assert qt.get_params() == QuantileTransformer(n_quantiles=263, output_distribution="normal",
                                                  random_state=42).get_params()
    assert isinstance(normal_transformer("mid_rank", 1000, 42, 263), MidRankNormalTransformer)


def test_an_unknown_normal_score_is_refused(tmp_path: Path) -> None:
    """normal_transformer and the config both refuse a kind that does not exist.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    with pytest.raises(ValueError, match="mid_rank"):
        normal_transformer("ranks", 1000, 42, 10)
    config = tmp_path / "cfg.yaml"
    _tiny_config(config, _single_input(tmp_path))
    with pytest.raises(SystemExit, match="preprocessing.normal_score"):
        load_config(str(config), ["preprocessing.normal_score=ranks"])


def _build(tmp_path: Path, make_input, normal_score: str) -> tuple[Experiment, str]:
    """Build the processed dataset of fake data with a normal score.

    Args:
        tmp_path (Path): Temporary folder.
        make_input: Writes the fake input and gives the input section (_single_input or _tables_input).
        normal_score (str): preprocessing.normal_score.

    Returns:
        tuple[Experiment, str]: The experiment, and the config path.
    """
    config = tmp_path / "cfg.yaml"
    _tiny_config(config, make_input(tmp_path))
    experiment = Experiment(tmp_path / "experiment")
    experiment.create()
    build_dataset(load_config(str(config), [f"preprocessing.normal_score={normal_score}",
                                            "preprocessing.quantile_transformer.n_quantiles=1000"]), experiment)
    return experiment, str(config)


@pytest.mark.parametrize("make_input", [_single_input, _tables_input], ids=["single_csv", "tables_with_visits"])
def test_sklearn_quantile_is_todays_transform(make_input, tmp_path: Path) -> None:
    """The default: each column is today's QuantileTransformer fitted on the clipped float32 values.

    Args:
        make_input: Writes the fake input (both input modes).
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    experiment, config = _build(tmp_path, make_input, "sklearn_quantile")
    with open(experiment.metadata_json, encoding="utf-8") as f:
        continuous_cols = json.load(f)["continuous_cols"]
    with open(experiment.quantile_transformers, "rb") as f:     # written by build_dataset just above
        transformers = pickle.load(f)
    data = pd.read_csv(experiment.dataset_csv, low_memory=False).iloc[1:]
    clipped = clip_continuous(load_raw_continuous(load_config(config)).to_numpy(dtype=np.float32), 2.0, 98.0)
    for i, col in enumerate(continuous_cols):
        assert isinstance(transformers[col], QuantileTransformer)
        values = clipped[:, i]
        observed = ~np.isnan(values)
        expected = QuantileTransformer(n_quantiles=int(observed.sum()), output_distribution="normal",
                                       random_state=42).fit_transform(values[observed].reshape(-1, 1)).ravel()
        np.testing.assert_allclose(data[col].astype(float).to_numpy()[observed], expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("make_input", [_single_input, _tables_input], ids=["single_csv", "tables_with_visits"])
def test_mid_rank_has_no_isolated_bound_and_decodes_to_the_clipped_values(make_input, tmp_path: Path) -> None:
    """mid_rank: no score near +-5.2, and decoding the processed scores gives the clipped values back.

    Args:
        make_input: Writes the fake input (both input modes).
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    experiment, config = _build(tmp_path, make_input, "mid_rank")
    with open(experiment.metadata_json, encoding="utf-8") as f:
        continuous_cols = json.load(f)["continuous_cols"]
    with open(experiment.quantile_transformers, "rb") as f:     # written by build_dataset just above
        transformers = pickle.load(f)
    data = pd.read_csv(experiment.dataset_csv, low_memory=False).iloc[1:]
    scores = data[continuous_cols].astype(float)
    assert scores.abs().max().max() < 3
    raw = load_raw_continuous(load_config(config))
    clipped = clip_continuous(raw.to_numpy(dtype=np.float32), 2.0, 98.0)
    for i, col in enumerate(continuous_cols):
        back = inverse_quantile(scores[col].to_numpy(), transformers[col])
        np.testing.assert_allclose(back, clipped[:, i], rtol=1e-6, equal_nan=True)


# ---- the +-5.2 diagnostic --------------------------------------------------------------------------

def test_bound_shares_count_each_side() -> None:
    """Shares of the observed scores at -5.199 and +5.199; missing scores are not counted."""
    z = np.array([-SKLEARN_BOUND, -SKLEARN_BOUND, 0.0, 1.0, SKLEARN_BOUND, np.nan])
    assert bound_shares(z) == (0.4, 0.2)
    assert bound_shares(np.array([np.nan])) == (None, None)


def test_mid_rank_max_of_distinct_values() -> None:
    """The largest mid-rank score of n distinct values is Phi^-1(1 - 0.5/n); no value: None."""
    assert mid_rank_max(np.arange(100.0)) == pytest.approx(norm.ppf(1 - 0.5 / 100))
    assert mid_rank_max(np.array([np.nan])) is None


def test_the_table_sees_a_floor_level_on_the_bound() -> None:
    """A Likert-like column (25 % floor), float32 as in build_dataset: today the floor rows sit at -5.199; the
    table counts them, with and without the clip, and gives the mid-rank extreme instead."""
    x = np.repeat([0.0, 1.0, 2.0, 3.0, 4.0], [125, 150, 100, 75, 50])
    raw = pd.DataFrame({"item": np.random.default_rng(0).permutation(x)})
    clipped = clip_continuous(raw.to_numpy(dtype=np.float32), 2.0, 98.0)
    processed = pd.DataFrame({"item": QuantileTransformer(n_quantiles=500, output_distribution="normal",
                                                          random_state=42).fit_transform(clipped).ravel()})
    row = bound_counts_table(raw, processed, (2.0, 98.0), 1000, 42)[0]
    assert row["observed"] == 500 and row["distinct"] == 5
    assert row["low"] == pytest.approx(0.25) and row["high"] == 0.0
    assert row["no_clip"] == pytest.approx(0.25)
    assert row["mid_rank_max"] == pytest.approx(norm.ppf(1 - 0.05))


def test_the_table_refuses_tables_that_do_not_match() -> None:
    """Different columns or rows in the raw and processed tables: a ValueError."""
    with pytest.raises(ValueError):
        bound_counts_table(pd.DataFrame({"a": [1.0, 2.0]}), pd.DataFrame({"b": [0.0, 1.0]}), (2.0, 98.0), 10, 0)


def test_the_diagnostic_prints_and_saves_no_value(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """On a built experiment: sentences in the terminal, a page and a JSON; no patient value anywhere.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
        capsys (pytest.CaptureFixture[str]): Captured output (pytest fixture).
    """
    experiment, config = _build(tmp_path, _single_input, "sklearn_quantile")
    capsys.readouterr()
    bound_counts(load_config(config), experiment)
    printed = capsys.readouterr().out
    saved = Path(experiment.bound_counts_json).read_text(encoding="utf-8")
    page = Path(experiment.bound_counts_html).read_text(encoding="utf-8")
    raw = load_raw_continuous(load_config(config))
    # the fake values with decimals (e.g. a BMI of 25.43): none may appear in what is printed or saved
    values = {f"{v:g}" for v in raw.to_numpy().ravel() if not np.isnan(v) and abs(v) >= 10 and v != round(v)}
    assert not [v for v in values if v in printed or v in saved or v in page]
    assert "continuous columns have patients at +-5.2" in printed and experiment.bound_counts_html in printed
    assert all(c in page for c in raw.columns)


def _likert_experiment() -> tuple[list[dict[str, object]], dict[str, dict[str, list[int]]]]:
    """Fake columns built as build_dataset does (float32, p2/p98 clip, today's transform): a Likert-like item with
    a 25 % floor at 0, a constant column, and an ordinary continuous column.

    Returns:
        tuple[list[dict[str, object]], dict[str, dict[str, list[int]]]]: The table rows and the histograms.
    """
    rng = np.random.default_rng(0)
    raw = pd.DataFrame({"item": np.repeat([0.0, 1.0, 2.0, 3.0, 4.0], [100, 120, 80, 60, 40]),
                        "constant": np.full(400, 1.0), "age": rng.normal(40, 12, 400).round(1)})
    clipped = clip_continuous(raw.to_numpy(dtype=np.float32), 2.0, 98.0)
    processed = pd.DataFrame({c: QuantileTransformer(n_quantiles=400, output_distribution="normal", random_state=42)
                              .fit_transform(clipped[:, [i]]).ravel() for i, c in enumerate(raw.columns)})
    rows = bound_counts_table(raw, processed, (2.0, 98.0), 1000, 42)
    _, clipped, scores = column_arrays(raw, processed, (2.0, 98.0))
    return rows, histograms([str(r["column"]) for r in affected(rows)], list(raw.columns), clipped, scores)


def test_affected_columns_are_ranked_worst_first() -> None:
    """The constant column (100 %) first, then the 25 % floor; the ordinary continuous column is not affected."""
    rows, _ = _likert_experiment()
    assert [r["column"] for r in affected(rows)] == ["constant", "item"]
    assert affected(rows)[1]["low"] == pytest.approx(0.25)


def test_the_sentences_name_the_worst_column_and_the_fix() -> None:
    """Counts of affected columns, the worst with its share and count, and the largest mid_rank score."""
    rows, _ = _likert_experiment()
    text = sentences(rows, "sklearn_quantile")
    assert text[0].startswith("2 of 3 continuous columns have patients at +-5.2")
    assert "constant, 100.0% of its patients (400 of 400)" in text[1]
    assert "beyond +-2.3" in text[2]
    assert sentences([], "mid_rank") == ["0 of 0 continuous columns have patients at +-5.2 in this experiment "
                                         "(normal_score: mid_rank). On a bell curve, about 1 patient in 10 million "
                                         "would be that far."]


def test_the_histograms_count_every_patient_and_move_the_floor() -> None:
    """Each histogram counts every observed patient; today the floor is in the -5.2 interval, with mid_rank not."""
    _, hists = _likert_experiment()
    bound_bin = int(np.searchsorted(HIST_EDGES, -SKLEARN_BOUND)) - 1
    item = hists["item"]
    assert sum(item["experiment"]) == sum(item["mid_rank"]) == 400
    assert item["experiment"][bound_bin] == 100 and item["mid_rank"][bound_bin] == 0
    assert score_histogram(np.array([np.nan, 9.0, -9.0]))[0] == 1      # outside the range: the end intervals


def test_the_page_shows_the_graphs_and_the_table(tmp_path: Path) -> None:
    """The page holds the sentences, the two figures, and one table row per column with a hint on each header.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    rows, hists = _likert_experiment()
    path = tmp_path / "page.html"
    write_page(rows, hists, "sklearn_quantile", str(path), "test")
    page = path.read_text(encoding="utf-8")
    assert page.count("data:image/png;base64,") == 2
    assert page.count("<tr") == 1 + 3 and 'title="share of these patients' in page
    assert "Worst: constant" in page


def test_the_page_without_an_affected_column_has_no_graph(tmp_path: Path) -> None:
    """No patient at +-5.2: no figure, the sentence says 0 columns, the table is still there.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    rows = [{"column": "a", "observed": 10, "distinct": 10, "low": 0.0, "high": 0.0, "no_clip": 0.0,
             "mid_rank_max": 1.6}]
    path = tmp_path / "page.html"
    write_page(rows, {}, "mid_rank", str(path), "test")
    page = path.read_text(encoding="utf-8")
    assert "data:image/png" not in page and "0 of 1 continuous columns" in page and "<td>a</td>" in page


def test_the_diagnostic_names_the_missing_step(tmp_path: Path) -> None:
    """An experiment without its processed dataset: the error names build_dataset.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    config = tmp_path / "cfg.yaml"
    _tiny_config(config, _single_input(tmp_path))
    experiment = Experiment(tmp_path / "experiment")
    experiment.create()
    with pytest.raises(FileNotFoundError, match="build_dataset"):
        bound_counts(load_config(str(config)), experiment)


@pytest.mark.slow
@pytest.mark.parametrize("setting", ["mid_rank", "auto"])
def test_the_whole_pipeline_runs_with_another_normal_score(setting: str, tmp_path: Path) -> None:
    """run_pipeline.py runs to the end with mid_rank or auto, on fake data with a Likert-like column (so auto
    mixes both methods), and the report shows the choice of each column.

    Args:
        setting (str): preprocessing.normal_score.
        tmp_path (Path): Temporary folder (pytest fixture); the experiment folder is created in it.
    """
    config = tmp_path / "smoke.config.yaml"
    _tiny_config(config, _likert_input(tmp_path))
    done = subprocess.run([sys.executable, str(ROOT / "run_pipeline.py"), "--config", str(config),
                           "--set", f"preprocessing.normal_score={setting}",
                           "--set", "preprocessing.quantile_transformer.n_quantiles=1000"],
                          cwd=tmp_path, capture_output=True, text=True, timeout=1800)
    assert done.returncode == 0, f"the pipeline failed:\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}"
    exp = next((tmp_path / "experiments").iterdir())
    report = (exp / "diffusion" / "report.html").read_text(encoding="utf-8")
    assert f"Setting: <b>{setting}</b>" in report and "<td>item</td><td>mid_rank</td>" in report


# ---- auto: the normal score chosen per column -------------------------------------------------------

def _float32(values: np.ndarray) -> np.ndarray:
    """Values as build_dataset gives them to the normal score: float32, shape (n, 1).

    Args:
        values (np.ndarray): The values.

    Returns:
        np.ndarray: Shape (n, 1), float32.
    """
    return np.asarray(values, dtype=np.float32).reshape(-1, 1)


LIKERT = np.repeat([0.0, 1.0, 2.0, 3.0, 4.0], [100, 120, 80, 60, 40])        # 25 % floor at 0


def test_auto_keeps_an_ordinary_column_unchanged() -> None:
    """An ordinary continuous column (clipped, values around 40): no patient at +-5.2, today's scores kept."""
    x = clip_continuous(_float32(np.random.default_rng(0).normal(40, 12, 400).round(1)), 2.0, 98.0)
    qt, scores, record = choose_normal_score("auto", x, 1000, 42)
    expected = QuantileTransformer(n_quantiles=400, output_distribution="normal", random_state=42).fit_transform(x)
    assert isinstance(qt, QuantileTransformer) and record["method"] == "sklearn_quantile"
    np.testing.assert_array_equal(scores, expected)
    assert record["share_at_bound_with_sklearn"] == 0.0 and "kept" in record["reason"]


@pytest.mark.parametrize("values, share", [(LIKERT, 0.25), (np.full(50, 1.0), 1.0), (np.repeat([0.0, 1.0], [40, 10]), 1.0)],
                         ids=["25% floor at 0", "constant at 1", "0/1"])
def test_auto_switches_a_broken_column_to_mid_rank(values: np.ndarray, share: float) -> None:
    """Columns with patients at +-5.2 under today's method are switched; the reason gives the share.

    Args:
        values (np.ndarray): The column.
        share (float): Its share of patients at +-5.2 with sklearn_quantile.
    """
    qt, scores, record = choose_normal_score("auto", _float32(values), 1000, 42)
    assert isinstance(qt, MidRankNormalTransformer) and record["method"] == "mid_rank"
    assert record["share_at_bound_with_sklearn"] == pytest.approx(share)
    assert np.abs(scores).max() < 3 and f"{100 * share:.1f}%" in record["reason"]


def test_auto_keeps_a_large_constant_that_sklearn_does_not_break() -> None:
    """A constant column at 40 (float32): scikit-learn gives it 0, not -5.2, so auto keeps it."""
    _, scores, record = choose_normal_score("auto", _float32(np.full(50, 40.0)), 1000, 42)
    assert record["method"] == "sklearn_quantile" and np.all(scores == 0)


def test_one_method_settings_apply_to_every_column() -> None:
    """sklearn_quantile keeps a broken column as it is; mid_rank switches an ordinary one; both say why."""
    _, scores, record = choose_normal_score("sklearn_quantile", _float32(LIKERT), 1000, 42)
    assert record["method"] == "sklearn_quantile" and share_at_bound(scores) == pytest.approx(0.25)
    assert record["reason"].startswith("set in the config")
    qt, _, record = choose_normal_score("mid_rank", _float32(np.arange(100.0)), 1000, 42)
    # unclipped: the lowest and the highest of 100 patients are at +-5.2 with sklearn_quantile
    assert isinstance(qt, MidRankNormalTransformer) and record["share_at_bound_with_sklearn"] == 0.02


def test_an_unknown_setting_is_refused_by_the_choice() -> None:
    """A setting that does not exist: a ValueError naming the valid ones."""
    with pytest.raises(ValueError, match="auto"):
        choose_normal_score("ranks", _float32(LIKERT), 1000, 42)


def test_share_at_bound_counts_both_sides_and_ignores_missing() -> None:
    """Patients at -5.199 and +5.199 are counted; missing scores are not; no score gives 0."""
    assert share_at_bound(np.array([-SKLEARN_BOUND, SKLEARN_BOUND, 0.0, np.nan])) == pytest.approx(2 / 3)
    assert share_at_bound(np.array([np.nan])) == 0.0


def test_the_printed_choices_hold_names_and_shares_only() -> None:
    """auto: how many columns use each method, and the switched ones with their share; no value."""
    choices = {"item": {"method": "mid_rank", "share_at_bound_with_sklearn": 0.25, "reason": "auto"},
               "age": {"method": "sklearn_quantile", "share_at_bound_with_sklearn": 0.0, "reason": "auto"}}
    text = describe_choices("auto", choices)
    assert "1 of 2 columns use mid_rank, 1 use sklearn_quantile" in text and "item 25.0%" in text
    assert "age" not in text


def _likert_input(folder: Path) -> dict:
    """The fake single CSV of the smoke test, plus a Likert-like continuous column with a 25 % floor at 0.

    Args:
        folder (Path): Where to write it.

    Returns:
        dict: The input section of the config.
    """
    columns = _fake_columns(N_PATIENTS, seed=0)
    columns["item"] = ("continue", np.random.default_rng(3).choice(
        ["0", "1", "2", "3", "4"], N_PATIENTS, p=[0.25, 0.3, 0.2, 0.15, 0.1]))
    _write_csv(folder / "patients.csv", columns)
    return {"mode": "single", "csv": str(folder / "patients.csv")}


def test_build_dataset_with_auto_switches_only_the_broken_column(tmp_path: Path) -> None:
    """auto on fake data: the Likert-like column uses mid_rank, the others keep exactly today's scores, and the
    choices are saved with their reason.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    built = {}
    for setting in ("sklearn_quantile", "auto"):
        folder = tmp_path / setting
        folder.mkdir()
        built[setting], _ = _build(folder, _likert_input, setting)
    data = {k: pd.read_csv(e.dataset_csv, low_memory=False).iloc[1:] for k, e in built.items()}
    record = json.loads(Path(built["auto"].normal_scores_json).read_text(encoding="utf-8"))
    assert record["setting"] == "auto"
    assert {c for c, r in record["columns"].items() if r["method"] == "mid_rank"} == {"item"}
    assert data["auto"]["item"].astype(float).abs().max() < 3
    assert data["sklearn_quantile"]["item"].astype(float).abs().max() == pytest.approx(SKLEARN_BOUND, abs=1e-3)
    for col in ("age", "bmi", "score", "dose"):
        pd.testing.assert_series_equal(data["auto"][col], data["sklearn_quantile"][col])


def test_the_report_section_lists_each_column_and_why() -> None:
    """The Preprocessing section: the setting, the counts, one row per column with its method and reason."""
    record = {"setting": "auto", "columns": {
        "item": {"method": "mid_rank", "share_at_bound_with_sklearn": 0.25,
                 "reason": "auto: 25.0% of its patients at +-5.2 with sklearn_quantile, so mid_rank"},
        "age": {"method": "sklearn_quantile", "share_at_bound_with_sklearn": 0.0,
                "reason": "auto: no patient at +-5.2 with sklearn_quantile, so kept"}}}
    page = _normal_scores_section_html(record)
    assert "<b>auto</b>" in page and "1 of 2 columns use mid_rank" in page
    assert page.index("<td>item</td>") < page.index("<td>age</td>")          # switched columns first
    assert "25.0% of its patients" in page and "so kept" in page


def test_the_report_section_of_an_older_experiment_says_it_is_not_recorded() -> None:
    """No processed/normal_scores.json (older experiment): the section says so, every column used sklearn_quantile."""
    page = _normal_scores_section_html(None)
    assert "Not recorded" in page and "sklearn_quantile" in page and "<table>" not in page


def test_the_config_accepts_auto(tmp_path: Path) -> None:
    """preprocessing.normal_score: auto is a valid setting.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    config = tmp_path / "cfg.yaml"
    _tiny_config(config, _single_input(tmp_path))
    assert load_config(str(config), ["preprocessing.normal_score=auto"]).preprocessing.normal_score == "auto"
