"""Tests of deepsynth/diffusion/tail_weighting.py: extreme patients drawn more often in the diffusion training.

Covers the tail rule (beyond_real_tail), the extremeness count, the weights, the weighted batches, the weights saved
with the latent split, the training itself, and the config keys diffusion.tail_weighting.*.
All data are made up here.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from deepsynth.diffusion.tail_weighting import (
    describe_weights,
    ordinal_extreme,
    patient_extremeness,
    sampling_weights,
    tail_weights,
    weighted_batches,
)
from deepsynth.diffusion.train import _prepare_latent_dataset_dir, train
from deepsynth.diffusion.utils import denoiser_params, latent_transform_config
from deepsynth.evaluation.tails import beyond_real_tail
from test_diffusion_search_tails import _load_with

N_PATIENTS = 100


# ---------------------------------------------------------------- beyond_real_tail


def test_beyond_real_tail_marks_the_outer_five_percent_on_each_side() -> None:
    """1..100 at level 0.05: 96..100 are beyond p95 and 1..5 beyond p5."""
    values = np.arange(1, 101, dtype=float)
    upper = beyond_real_tail(values, 0.05, "upper")
    lower = beyond_real_tail(values, 0.05, "lower")
    assert values[upper].tolist() == [96, 97, 98, 99, 100]
    assert values[lower].tolist() == [1, 2, 3, 4, 5]


def test_beyond_real_tail_never_marks_a_missing_value() -> None:
    """NaN is never beyond, and does not move the threshold of the observed values."""
    values = np.concatenate([np.arange(1, 101, dtype=float), [np.nan] * 50])
    upper = beyond_real_tail(values, 0.05, "upper")
    assert not upper[100:].any()
    assert values[upper].tolist() == [96, 97, 98, 99, 100]


def test_beyond_real_tail_with_no_observed_value_marks_nothing() -> None:
    """All missing: no patient is beyond."""
    assert not beyond_real_tail(np.full(5, np.nan), 0.05, "upper").any()


def test_beyond_real_tail_of_a_constant_marks_nothing() -> None:
    """A constant variable has no tail."""
    assert not beyond_real_tail(np.full(20, 3.0), 0.05, "upper").any()
    assert not beyond_real_tail(np.full(20, 3.0), 0.05, "lower").any()


@pytest.mark.parametrize("level, side", [(0.0, "upper"), (0.5, "upper"), (0.05, "middle")])
def test_beyond_real_tail_rejects_an_invalid_level_or_side(level: float, side: str) -> None:
    """A level outside (0, 0.5) or an unknown side is an error.

    Args:
        level (float): The tail level.
        side (str): The side.
    """
    with pytest.raises(ValueError):
        beyond_real_tail(np.arange(10, dtype=float), level, side)


# ---------------------------------------------------------------- ordinal_extreme


def test_ordinal_extreme_marks_the_lowest_and_highest_observed_level() -> None:
    """Levels 0..2: 0 and 2 are extreme; -1 and NaN are missing, never extreme."""
    codes = np.array([0, 1, 2, 2, -1, np.nan, 1])
    assert ordinal_extreme(codes).tolist() == [True, False, True, True, False, False, False]


def test_ordinal_extreme_with_one_level_marks_nothing() -> None:
    """A single observed level has no extreme."""
    assert not ordinal_extreme(np.array([1, 1, -1, np.nan])).any()


def test_ordinal_extreme_with_no_observed_level_marks_nothing() -> None:
    """Only missing codes: no extreme."""
    assert not ordinal_extreme(np.array([-1, np.nan])).any()


# ---------------------------------------------------------------- patient_extremeness


def _processed(tmp_path: Path, a: np.ndarray, b: np.ndarray, o: np.ndarray) -> tuple[str, str]:
    """Write a fake processed dataset (row 0 = types) and its metadata.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
        a (np.ndarray): Continuous column a.
        b (np.ndarray): Continuous column b.
        o (np.ndarray): Ordinal column o (codes, -1 = missing).

    Returns:
        tuple[str, str]: The paths of dataset.csv and metadata.json.
    """
    data = pd.DataFrame({"a": a, "b": b, "o": o, "c": np.zeros(len(a), dtype=int)})
    types = pd.DataFrame([{"a": "continue", "b": "continue", "o": "ord", "c": "cat"}])
    csv = tmp_path / "dataset.csv"
    pd.concat([types, data.astype(object)], ignore_index=True).to_csv(csv, index=False)
    meta = tmp_path / "metadata.json"
    meta.write_text(json.dumps({"continuous_cols": ["a", "b"], "ordinal_cols": ["o"]}))
    return str(csv), str(meta)


def _columns() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Columns where patient 99 is extreme on a and b, patient 0 on a and b, the middle on neither.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: a = 1..100, b = 100..1, o = 0..4 repeated.
    """
    a = np.arange(1, N_PATIENTS + 1, dtype=float)
    return a, a[::-1].copy(), np.arange(N_PATIENTS) % 5


def test_patient_extremeness_counts_the_variables_beyond_either_tail(tmp_path: Path) -> None:
    """Patients 0..4 and 95..99 are beyond on a and on b: 2; the others 0.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    csv, meta = _processed(tmp_path, *_columns())
    counts = patient_extremeness(csv, meta, 0.05, include_ordinal=False)
    expected = np.zeros(N_PATIENTS, dtype=int)
    expected[:5] = 2
    expected[95:] = 2
    assert counts.tolist() == expected.tolist()


def test_patient_extremeness_adds_the_ordinal_columns_when_asked(tmp_path: Path) -> None:
    """With include_ordinal, levels 0 and 4 of o add 1.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    a, b, o = _columns()
    csv, meta = _processed(tmp_path, a, b, o)
    without = patient_extremeness(csv, meta, 0.05, include_ordinal=False)
    with_ordinal = patient_extremeness(csv, meta, 0.05, include_ordinal=True)
    assert (with_ordinal - without).tolist() == ((o == 0) | (o == 4)).astype(int).tolist()


def test_patient_extremeness_never_counts_a_missing_value(tmp_path: Path) -> None:
    """A patient missing on a counts only b.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    a, b, o = _columns()
    a[99] = np.nan
    csv, meta = _processed(tmp_path, a, b, o)
    counts = patient_extremeness(csv, meta, 0.05, include_ordinal=False)
    assert counts[99] == 1


def test_patient_extremeness_rejects_a_listed_column_absent_from_the_dataset(tmp_path: Path) -> None:
    """A column of the metadata that the dataset lacks is an error, not a silent zero.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    csv, meta = _processed(tmp_path, *_columns())
    Path(meta).write_text(json.dumps({"continuous_cols": ["a", "absent"], "ordinal_cols": []}))
    with pytest.raises(ValueError, match="absent"):
        patient_extremeness(csv, meta, 0.05, include_ordinal=False)


# ---------------------------------------------------------------- tail_weights and describe_weights


def test_tail_weights_follow_one_plus_alpha_times_the_capped_count() -> None:
    """alpha 1, cap 3: counts 0, 1, 3, 7 give 1, 2, 4, 4."""
    assert tail_weights(np.array([0, 1, 3, 7]), 1.0, 3).tolist() == [1.0, 2.0, 4.0, 4.0]


def test_tail_weights_with_alpha_zero_are_uniform() -> None:
    """alpha 0: every weight is 1."""
    assert tail_weights(np.array([0, 2, 9]), 0.0, 3).tolist() == [1.0, 1.0, 1.0]


@pytest.mark.parametrize("counts, alpha, cap", [
    (np.array([0, 1]), -0.5, 3),
    (np.array([0, 1]), 1.0, 0),
    (np.array([0, -1]), 1.0, 3),
])
def test_tail_weights_reject_invalid_settings(counts: np.ndarray, alpha: float, cap: int) -> None:
    """A negative alpha, a cap below 1 or a negative count is an error.

    Args:
        counts (np.ndarray): The extremeness counts.
        alpha (float): The alpha.
        cap (int): The cap.
    """
    with pytest.raises(ValueError):
        tail_weights(counts, alpha, cap)


def test_describe_weights_reports_counts_and_shares_only() -> None:
    """Counts per group and the share of extreme patients, uniform and weighted."""
    counts = np.array([0, 0, 1, 3, 5])
    text = describe_weights(counts, tail_weights(counts, 1.0, 3), 3)
    assert "2 at 0, 1 at 1, 0 at 2, 2 at 3 or more" in text
    assert "60.0% of the patients" in text
    assert "83.3% of the patients drawn" in text


def test_describe_weights_of_no_patient_does_not_fail() -> None:
    """An empty table reports zeros."""
    text = describe_weights(np.array([], dtype=int), np.array([]), 3)
    assert "0.0%" in text


# ---------------------------------------------------------------- weighted_batches


def _rows(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """x = the row index, y = zeros.

    Args:
        n (int): Number of rows.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: x of shape (n, 1) and y of shape (n, 1).
    """
    return torch.arange(n, dtype=torch.float32).unsqueeze(1), torch.zeros(n, 1)


def test_weighted_batches_draw_rows_in_proportion_to_their_weight() -> None:
    """Weights 1 and 3: row 1 is about 75 % of the draws."""
    x, y = _rows(2)
    batches = weighted_batches(x, y, np.array([1.0, 3.0]), 1000, seed=0)
    drawn = torch.cat([next(batches)[0] for _ in range(20)]).squeeze(1)
    assert abs(float((drawn == 1).float().mean()) - 0.75) < 0.02


def test_weighted_batches_keep_x_and_y_paired() -> None:
    """Each drawn x comes with the y of the same row."""
    x = torch.arange(10, dtype=torch.float32).unsqueeze(1)
    y = 10 * torch.arange(10).unsqueeze(1)
    bx, by = next(weighted_batches(x, y, np.ones(10), 50, seed=3))
    assert torch.equal(by, (10 * bx).long())


def test_weighted_batches_are_the_same_for_the_same_seed() -> None:
    """Same seed, same batches; another seed, other batches."""
    x, y = _rows(50)
    w = np.linspace(1, 4, 50)
    first = [next(b)[0] for b in [weighted_batches(x, y, w, 32, seed=7)] for _ in range(3)]
    again = [next(b)[0] for b in [weighted_batches(x, y, w, 32, seed=7)] for _ in range(3)]
    other = next(weighted_batches(x, y, w, 32, seed=8))[0]
    assert all(torch.equal(p, q) for p, q in zip(first, again))
    assert not torch.equal(first[0], other)


def test_weighted_batches_do_not_touch_the_global_random_state() -> None:
    """The draws use a generator of their own: the rest of the training sees the same random numbers."""
    x, y = _rows(20)
    torch.manual_seed(0)
    expected = torch.rand(3)
    torch.manual_seed(0)
    batches = weighted_batches(x, y, np.ones(20), 8, seed=1)
    next(batches)
    next(batches)
    assert torch.equal(torch.rand(3), expected)


@pytest.mark.parametrize("weights", [np.ones(4), np.array([1.0, 0.0, 1.0, 1.0, 1.0]),
                                     np.array([1.0, np.nan, 1.0, 1.0, 1.0]), np.array([1.0, -1.0, 1.0, 1.0, 1.0])])
def test_weighted_batches_reject_mismatched_or_invalid_weights(weights: np.ndarray) -> None:
    """Weights not one per row, zero, NaN or negative are an error.

    Args:
        weights (np.ndarray): The weights for 5 rows.
    """
    x, y = _rows(5)
    with pytest.raises(ValueError):
        next(weighted_batches(x, y, weights, 4, seed=0))


# ---------------------------------------------------------------- sampling_weights


def test_sampling_weights_with_alpha_zero_reads_nothing() -> None:
    """alpha 0 returns None without opening the dataset (the paths do not exist)."""
    settings = SimpleNamespace(alpha=0.0, cap=3, level=0.05, include_ordinal=False)
    assert sampling_weights(settings, "/absent/dataset.csv", "/absent/metadata.json") is None


def test_sampling_weights_compute_and_print_the_weights(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """alpha 1: the weights of the counts, and the log lines.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
        capsys (pytest.CaptureFixture): Captured output (pytest fixture).
    """
    csv, meta = _processed(tmp_path, *_columns())
    settings = SimpleNamespace(alpha=1.0, cap=3, level=0.05, include_ordinal=False)
    weights = sampling_weights(settings, csv, meta)
    counts = patient_extremeness(csv, meta, 0.05, include_ordinal=False)
    assert weights.tolist() == tail_weights(counts, 1.0, 3).tolist()
    assert "[tail weighting]" in capsys.readouterr().out


# ---------------------------------------------------------------- the latent split and the training


def _latents(tmp_path: Path, n: int = 60) -> str:
    """Latents whose column 0 is the row index (the others random).

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
        n (int): Number of rows.

    Returns:
        str: The path of the .npy file.
    """
    rng = np.random.default_rng(0)
    latents = rng.normal(size=(n, 4))
    latents[:, 0] = np.arange(n)
    path = tmp_path / "latents.npy"
    np.save(path, latents)
    return str(path)


def test_saved_weights_follow_the_training_rows(tmp_path: Path) -> None:
    """w_train.npy holds the weight of each row of X_num_train.npy, in the same order.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    latents = _latents(tmp_path)
    n = 60
    out = _prepare_latent_dataset_dir(latents, str(tmp_path / "with"), seed=4, sample_weights=np.arange(n) + 1.0)
    x_train = np.load(Path(out) / "X_num_train.npy")[:, 0]
    index = np.arange(n)
    row = x_train * index.std() + index.mean()  # undo the standardization of column 0
    np.testing.assert_allclose(np.load(Path(out) / "w_train.npy") - 1, row, atol=1e-9)


def test_weights_do_not_change_the_split(tmp_path: Path) -> None:
    """With or without weights, the split files are byte-identical; only w_train.npy is added.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    latents = _latents(tmp_path)
    plain = Path(_prepare_latent_dataset_dir(latents, str(tmp_path / "plain"), seed=4))
    weighted = Path(_prepare_latent_dataset_dir(latents, str(tmp_path / "w"), seed=4, sample_weights=np.ones(60)))
    assert sorted(p.name for p in weighted.iterdir()) == sorted([p.name for p in plain.iterdir()] + ["w_train.npy"])
    for path in plain.iterdir():
        assert path.read_bytes() == (weighted / path.name).read_bytes(), path.name


def test_weights_not_one_per_latent_row_are_rejected(tmp_path: Path) -> None:
    """A weight count other than the latent rows is an error.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    with pytest.raises(ValueError, match="sampling weights"):
        _prepare_latent_dataset_dir(_latents(tmp_path), str(tmp_path / "out"), sample_weights=np.ones(59))


def _train(parent: Path, latents: str, sample_weights: np.ndarray | None, change_val: bool = False) -> None:
    """A tiny training on the CPU.

    Args:
        parent (Path): The output folder.
        latents (str): The latents .npy.
        sample_weights (np.ndarray | None): The sampling weights.
        change_val (bool): Redraw the train split.
    """
    train(parent_dir=str(parent), latent_npy=latents, steps=4, lr=1e-3, batch_size=16,
          model_params=denoiser_params([16, 16], 0.0), num_timesteps=20, T_dict=latent_transform_config(0),
          device=torch.device("cpu"), seed=0, change_val=change_val, sample_weights=sample_weights)


def test_weighted_training_is_reproducible(tmp_path: Path) -> None:
    """Two weighted trainings with the same seed give the same model, bit for bit.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    latents = _latents(tmp_path)
    weights = np.linspace(1, 4, 60)
    _train(tmp_path / "one", latents, weights)
    _train(tmp_path / "two", latents, weights)
    one = torch.load(tmp_path / "one" / "model_ema.pt", weights_only=True)
    two = torch.load(tmp_path / "two" / "model_ema.pt", weights_only=True)
    assert all(torch.equal(one[k], two[k]) for k in one)


def test_weighted_training_differs_from_uniform_training(tmp_path: Path) -> None:
    """The weights change which rows the model sees, so the model changes.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    latents = _latents(tmp_path)
    _train(tmp_path / "uniform", latents, None)
    _train(tmp_path / "weighted", latents, np.linspace(1, 4, 60))
    uniform = torch.load(tmp_path / "uniform" / "model_ema.pt", weights_only=True)
    weighted = torch.load(tmp_path / "weighted" / "model_ema.pt", weights_only=True)
    assert not all(torch.equal(uniform[k], weighted[k]) for k in uniform)
    assert not (tmp_path / "uniform" / "vae_latents_dataset" / "w_train.npy").exists()


def test_training_rejects_weights_with_change_val(tmp_path: Path) -> None:
    """change_val would redraw the train split, so the weights would not follow its rows.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    with pytest.raises(ValueError, match="change_val"):
        _train(tmp_path, _latents(tmp_path), np.ones(60), change_val=True)


def test_training_rejects_weights_without_latents(tmp_path: Path) -> None:
    """Weights follow the latent rows: without latents they are an error.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    with pytest.raises(ValueError, match="latent_npy"):
        train(parent_dir=str(tmp_path), real_data_path=str(tmp_path), sample_weights=np.ones(3))


# ---------------------------------------------------------------- config


def test_the_fixture_with_tail_weighting_on_loads(tmp_path: Path) -> None:
    """alpha 1, cap 5, level 0.01, ordinal included: valid.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    def change(cfg: dict) -> None:
        cfg["diffusion"]["tail_weighting"] = {"alpha": 1.0, "cap": 5, "level": 0.01, "include_ordinal": True}
    assert _load_with(tmp_path, change) == ""


@pytest.mark.parametrize("key, value", [
    ("alpha", -1.0), ("alpha", "high"), ("cap", 0), ("cap", 1.5), ("level", 0.0), ("level", 0.5),
    ("include_ordinal", "yes"),
])
def test_invalid_tail_weighting_values_are_rejected(tmp_path: Path, key: str, value: object) -> None:
    """Out-of-range or mistyped values stop the run with the key named.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
        key (str): The key under diffusion.tail_weighting.
        value (object): The invalid value.
    """
    def change(cfg: dict) -> None:
        cfg["diffusion"]["tail_weighting"][key] = value
    assert f"diffusion.tail_weighting.{key}" in _load_with(tmp_path, change)


def test_a_missing_tail_weighting_block_is_rejected(tmp_path: Path) -> None:
    """The block is required (no defaults).

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    def change(cfg: dict) -> None:
        del cfg["diffusion"]["tail_weighting"]
    assert "diffusion.tail_weighting" in _load_with(tmp_path, change)


def test_the_configs_of_the_repository_keep_uniform_batches() -> None:
    """The example config and the test config keep today's training: alpha 0.

    Only the configs tracked in the repository are checked. The user's own configs (configs/, not tracked by git)
    are experiments: a run may use the tail weighting on purpose.
    """
    root = Path(__file__).resolve().parents[1]
    for path in (root / "run.config.example.yaml", root / "tests/fixtures/pipeline.config.yaml"):
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert cfg["diffusion"]["tail_weighting"]["alpha"] == 0.0, path
