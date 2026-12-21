"""The latent-size diagnostic (deepsynth/analysis/latent_pca.py), on fake data only."""

import json
from pathlib import Path

import numpy as np
import pytest

from deepsynth.analysis.latent_pca import (analyze, components_for, describe, draw_noise_share, effective_dimension,
                                           explained_variance, latent_pca, noise_reference, noise_share,
                                           pca_eigenvalues, pca_summary, plot_curves, shell_check)
from deepsynth.config import load_config
from deepsynth.experiment import Experiment

FIXTURE = Path(__file__).parent / "fixtures" / "pipeline.config.yaml"


def _factors(n: int = 2000, width: int = 100, k: int = 5, noise: float = 0.05, seed: int = 0) -> np.ndarray:
    """Data made of k hidden factors spread over many columns, plus a little noise.

    Args:
        n (int): Rows.
        width (int): Columns.
        k (int): Hidden factors.
        noise (float): Standard deviation of the added noise.
        seed (int): The seed.

    Returns:
        np.ndarray: The data, shape (n, width).
    """
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, k)) @ rng.normal(size=(k, width)) + noise * rng.normal(size=(n, width))


def test_five_hidden_factors_are_found() -> None:
    """5 factors in 100 columns: 95 % of the variance in at most 6 components, effective dimension about 5."""
    summary = pca_summary(_factors(), standardize=True)
    assert summary["components_for"]["95%"] <= 6
    assert 3 <= summary["effective_dimension"] <= 5.5


def test_pure_noise_is_close_to_the_noise_reference() -> None:
    """Gaussian noise has about the effective dimension of its own noise reference (another seed)."""
    rng = np.random.default_rng(42)
    noise = pca_summary(rng.standard_normal((2000, 100)), standardize=True)
    reference = noise_reference(2000, 100, standardize=True)
    assert noise["effective_dimension"] == pytest.approx(reference["effective_dimension"], rel=0.05)
    assert noise["effective_dimension"] > 80


def test_effective_dimension_of_simple_spectra() -> None:
    """Equal eigenvalues give their number; one large and the others tiny give about 1."""
    assert effective_dimension(np.ones(512)) == pytest.approx(512)
    assert effective_dimension(np.r_[100.0, np.full(511, 1e-6)]) == pytest.approx(1, abs=0.01)


def test_the_curve_and_the_components_agree() -> None:
    """Explained variance grows to 1; components_for gives the first k reaching each share."""
    eigenvalues = np.array([5.0, 3.0, 1.0, 0.5, 0.5])
    curve = explained_variance(eigenvalues, ks=(1, 2, 5, 10))
    assert curve == {"1": 0.5, "2": 0.8, "5": 1.0}                    # k = 10 > 5 eigenvalues: skipped
    assert components_for(eigenvalues, (0.80, 0.90, 0.95, 0.99)) == {"80%": 2, "90%": 3, "95%": 4, "99%": 5}


def test_standardising_gives_a_tiny_dimension_full_weight() -> None:
    """One useful column and one with a tiny spread: raw PCA sees 1 direction, standardised PCA sees 2."""
    rng = np.random.default_rng(0)
    x = np.c_[rng.normal(size=1000), 0.01 * rng.normal(size=1000)]
    assert effective_dimension(pca_eigenvalues(x, standardize=False)) < 1.01
    assert effective_dimension(pca_eigenvalues(x, standardize=True)) > 1.9


def test_a_constant_column_is_dropped_when_standardising() -> None:
    """A constant column has no variance: it is left out, not divided by 0."""
    x = np.c_[_factors(500, 10, 2), np.ones(500)]
    assert len(pca_eigenvalues(x, standardize=True)) == 10


@pytest.mark.parametrize("x", [np.ones(10), np.ones((1, 5)), np.array([[1.0, np.nan], [2.0, 3.0]]),
                               np.ones((5, 3))], ids=["1-D", "one row", "nan", "all constant"])
def test_invalid_data_is_refused(x: np.ndarray) -> None:
    """Not a matrix, a single row, missing values, or no variance at all: a ValueError.

    Args:
        x (np.ndarray): The invalid data.
    """
    with pytest.raises(ValueError):
        pca_eigenvalues(x, standardize=True)


def test_noise_share_is_0_without_noise_and_1_without_signal() -> None:
    """sigma = 0 (logvar -800, exp gives exactly 0): no noise (0). mu the same for every patient: all noise (1)."""
    rng = np.random.default_rng(0)
    mu = rng.normal(size=(500, 8))
    assert noise_share(mu, np.full((500, 8), -800.0))["mean"] == 0.0
    assert noise_share(np.zeros((500, 8)), np.zeros((500, 8)))["mean"] == 1.0
    assert noise_share(np.zeros((500, 8)), np.zeros((500, 8)))["above_cut"] == 8


def test_a_dimension_without_any_spread_is_undefined() -> None:
    """mu constant and sigma = 0 on one dimension: its share is undefined, counted, left out of the mean."""
    mu = np.c_[np.random.default_rng(0).normal(size=100), np.zeros(100)]
    logvar = np.c_[np.zeros(100), np.full(100, -800.0)]
    share = noise_share(mu, logvar)
    assert share["undefined"] == 1 and share["dimensions"] == 2
    assert share["mean"] == pytest.approx(1 / (np.var(mu[:, 0]) + 1))


def test_draw_noise_share_is_measured_on_the_saved_draws() -> None:
    """Draws equal to mu: 0. Draws = mu + unit noise with var(mu) = 1: about 0.5."""
    rng = np.random.default_rng(0)
    mu = rng.normal(size=(20000, 4))
    assert draw_noise_share(mu.copy(), mu)["mean"] == 0.0
    assert draw_noise_share(mu + rng.normal(size=mu.shape), mu)["mean"] == pytest.approx(0.5, abs=0.02)


def test_shapes_that_do_not_match_are_refused() -> None:
    """mu and logvar, or the draws and mu, of different shapes: a ValueError."""
    with pytest.raises(ValueError):
        noise_share(np.zeros((10, 3)), np.zeros((10, 4)))
    with pytest.raises(ValueError):
        draw_noise_share(np.zeros((10, 3)), np.zeros((9, 3)))
    with pytest.raises(ValueError):
        shell_check(np.zeros((10, 3)), np.zeros((5, 4)))


def test_shell_check_same_distribution_gives_equal_percentiles() -> None:
    """Generated rows from the same distribution as the real ones: generated / real about 1 at every percentile."""
    rng = np.random.default_rng(0)
    cov = np.diag(np.linspace(0.5, 2, 20))
    real = rng.multivariate_normal(np.zeros(20), cov, size=4000)
    generated = rng.multivariate_normal(np.zeros(20), cov, size=2000)
    ratios = shell_check(real, generated)["generated_over_real"]
    assert all(r == pytest.approx(1, abs=0.05) for r in ratios.values())


def test_shell_check_shrunk_rows_stay_inside() -> None:
    """Generated rows shrunk x0.5 toward the centre: every percentile about half the real one."""
    rng = np.random.default_rng(0)
    real = rng.normal(size=(4000, 20))
    generated = 0.5 * rng.normal(size=(2000, 20))
    shell = shell_check(real, generated)
    assert all(0.4 < r < 0.6 for r in shell["generated_over_real"].values())
    assert shell["fit_rows"] == 2000 and shell["real_rows"] == 2000


def test_shell_check_held_out_half_avoids_the_fit_bias() -> None:
    """Many columns for few rows: rows used in the fit look closer than new rows, the held-out half does not."""
    rng = np.random.default_rng(1)
    real, generated = rng.normal(size=(600, 120)), rng.normal(size=(600, 120))
    # the plan's first version: fit on every real row, score the same real rows (biased)
    mean, cov = real.mean(axis=0), np.cov(real, rowvar=False) + 1e-3 * np.eye(120)
    from deepsynth.analysis.latent_pca import mahalanobis
    biased = np.median(mahalanobis(generated, mean, cov)) / np.median(mahalanobis(real, mean, cov))
    fair = shell_check(real, generated)["generated_over_real"]["50"]
    assert biased > 1.1 and fair == pytest.approx(1, abs=0.05)


def _fake_sets(n: int = 300, seed: int = 0) -> tuple[dict, np.ndarray, np.ndarray]:
    """Fake inputs of analyze: every set, and the continuous mu and logvar.

    Args:
        n (int): Patients.
        seed (int): The seed.

    Returns:
        tuple[dict, np.ndarray, np.ndarray]: The sets, mu, logvar.
    """
    rng = np.random.default_rng(seed)
    mu = _factors(n, 16, 3, seed=seed)
    logvar = np.full((n, 16), -2.0)
    draws = mu + np.exp(0.5 * logvar) * rng.normal(size=mu.shape)
    cat = _factors(n, 16, 4, seed=seed + 1)
    joint = np.c_[cat, draws]
    sets = {"joint": (joint, True), "categorical": (cat, True), "continuous_draws": (draws, True),
            "continuous_mu": (mu, False), "generated": (0.8 * joint[: n // 2], True)}
    return sets, mu, logvar


def _lists(node: object) -> list[list]:
    """Every list inside a JSON-like structure.

    Args:
        node (object): A dict, list or value.

    Returns:
        list[list]: The lists.
    """
    if isinstance(node, dict):
        return [x for v in node.values() for x in _lists(v)]
    if isinstance(node, list):
        return [node] + [x for v in node for x in _lists(v)]
    return []


def test_the_result_holds_only_aggregates(tmp_path: Path) -> None:
    """Every set is analysed; no list or mapping in the JSON has one entry per patient; the chart is written.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    sets, mu, logvar = _fake_sets(n=300)
    result = json.loads(json.dumps(analyze(sets, mu, logvar)))
    assert set(result["sets"]) == set(sets)
    assert all(len(x) < 300 for x in _lists(result))

    def sizes(node: object) -> list[int]:
        return ([len(node)] + [s for v in node.values() for s in sizes(v)]) if isinstance(node, dict) else []

    assert max(sizes(result)) < 300
    assert result["shell"]["generated_over_real"]["99"] < 1        # shrunk generated rows
    assert "continuous_draws" in describe(result)
    plot_curves(result, str(tmp_path / "curves.png"))
    assert (tmp_path / "curves.png").stat().st_size > 0


def test_a_missing_latent_file_is_named_with_its_step(tmp_path: Path) -> None:
    """An experiment without its joint latents: the diagnostic stops and names the step that writes them.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    experiment = Experiment(tmp_path / "experiment")
    experiment.create()
    with pytest.raises(FileNotFoundError, match="encode_with_fusion"):
        latent_pca(load_config(str(FIXTURE)), experiment)
    assert not Path(experiment.latent_pca_json).exists()
