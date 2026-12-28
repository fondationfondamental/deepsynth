"""The latent check (evaluate_latents): the KL of every latent dimension of each VAE, and which are dead.

The formula and the dead rule are tested on known values. The step itself runs on a tiny experiment
folder with two tiny VAEs trained for the test (a few epochs), laid out as the training steps write them.
"""

import contextlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from deepsynth.config import Config, load_config
from deepsynth.evaluation.latents import dimension_rows, evaluate_latents, kl_per_dimension, vae_summary
from deepsynth.experiment import Experiment
from deepsynth.report.generate import _latents_section_html
from deepsynth.vae_cat.model import encode_dataset_and_save
from deepsynth.vae_cat.model import train_vae as train_categorical
from deepsynth.vae_continue.model import train_vae as train_continuous

FIXTURE = Path(__file__).parent / "fixtures" / "pipeline.config.yaml"
COMMON = dict(batch_size=32, epochs=3, z_dim=4, val_ratio=0.2, beta_init=0.01, beta_min=0.01, beta_max=0.5,
              target_kld=1.0, Kp=0.01, Ki=0.001, hidden_dim=16, corr_ssim_weight=0.0, weight_decay=0.0,
              grad_clip=1.0, mask_weight=0.1, ssim_mask_threshold=0.5, ssim_alpha=0.5, ssim_min_batch=8,
              device="cpu", patience=5, learning_rate=1e-3)
CAT, ORD, CONT = ["sex", "site"], ["grade"], ["age", "score"]
N = 120


# ---- the formula and the rule, on known values


def test_kl_is_zero_for_the_empty_distribution() -> None:
    """mu = 0 and sigma = 1 (logvar = 0) for every patient: the dimension is N(0, 1), KL = 0."""
    assert kl_per_dimension(np.zeros((5, 3)), np.zeros((5, 3))).tolist() == [0.0, 0.0, 0.0]


def test_kl_of_a_known_patient() -> None:
    """mu = -1.2 and sigma = 0.2: KL = 1/2 (1.44 + 0.04 - 1 - ln 0.04) = 1.849..."""
    kl = kl_per_dimension(np.array([[-1.2]]), np.array([[np.log(0.04)]]))
    assert kl[0] == pytest.approx(0.5 * (1.44 + 0.04 - 1 - np.log(0.04)))
    assert kl[0] == pytest.approx(1.8494, abs=1e-4)


def test_kl_is_averaged_over_the_patients() -> None:
    """The KL of a dimension is the mean of the KL of each patient."""
    mu, logvar = np.array([[0.0], [2.0]]), np.zeros((2, 1))      # KL 0 and 2
    assert kl_per_dimension(mu, logvar)[0] == pytest.approx(1.0)


def test_rows_describe_each_dimension() -> None:
    """Each row gives the mean and spread of mu, the mean sigma, the KL and dead / active."""
    mu = np.array([[-1.2, 0.01], [0.3, -0.02], [1.5, 0.0]])
    logvar = np.log(np.array([[0.04, 0.98], [0.04, 0.98], [0.04, 0.98]]))
    useful, empty = dimension_rows(mu, logvar, threshold=0.05)
    assert useful["mean_mu"] == pytest.approx(0.2) and useful["spread_mu"] == pytest.approx(np.std([-1.2, 0.3, 1.5]))
    assert useful["mean_sigma"] == pytest.approx(0.2) and not useful["dead"]
    assert empty["kl"] < 0.05 and empty["dead"]


def test_a_kl_equal_to_the_threshold_is_not_dead() -> None:
    """The rule is KL < threshold, as in the VAE search: a KL exactly at the threshold is active."""
    mu, logvar = np.array([[0.3]]), np.zeros((1, 1))
    kl = float(kl_per_dimension(mu, logvar)[0])
    assert not dimension_rows(mu, logvar, threshold=kl)[0]["dead"]
    assert dimension_rows(mu, logvar, threshold=np.nextafter(kl, 1.0))[0]["dead"]


@pytest.mark.parametrize("threshold, dead", [(0.0, 0), (1e9, 3)])
def test_no_dimension_or_every_dimension_dead(threshold: float, dead: int) -> None:
    """A threshold of 0 marks no dimension dead; a huge one marks all of them dead.

    Args:
        threshold (float): The dead threshold.
        dead (int): The expected number of dead dimensions.
    """
    rng = np.random.default_rng(0)
    summary = vae_summary("VAE", 1, rng.normal(size=(10, 3)), rng.normal(size=(10, 3)), threshold, 0)
    assert summary["dead_dims"] == dead and summary["active_dims"] == 3 - dead


@pytest.mark.parametrize("mu, logvar", [
    (np.zeros((3, 2)), np.zeros((3, 3))),     # different shapes
    (np.zeros(3), np.zeros(3)),               # not (patients, dimensions)
    (np.zeros((0, 2)), np.zeros((0, 2))),     # no patient
])
def test_invalid_encoder_outputs_are_refused(mu: np.ndarray, logvar: np.ndarray) -> None:
    """mu and logvar must be two arrays (patients, dimensions) of the same shape, with patients.

    Args:
        mu (np.ndarray): The means.
        logvar (np.ndarray): The log-variances.
    """
    with pytest.raises(ValueError, match="same shape"):
        kl_per_dimension(mu, logvar)


# ---- the step, on two tiny trained VAEs


def _write_dataset(experiment: Experiment, rng: np.random.Generator) -> pd.DataFrame:
    """The processed dataset: type row first, codes for cat/ord (-1 = missing), floats with a few NaN.

    Args:
        experiment (Experiment): The experiment folder.
        rng (np.random.Generator): Random numbers.

    Returns:
        pd.DataFrame: The data rows, typed.
    """
    data = pd.DataFrame({"patient_id": np.arange(N), "sex": rng.integers(0, 2, N), "site": rng.integers(0, 3, N),
                         "grade": rng.integers(0, 4, N), "age": rng.normal(size=N), "score": rng.normal(size=N)})
    data.loc[rng.random(N) < 0.1, "site"] = -1
    data.loc[rng.random(N) < 0.1, "score"] = np.nan
    types = {"patient_id": "", "sex": "cat", "site": "cat", "grade": "ord", "age": "continue", "score": "continue"}
    pd.concat([pd.DataFrame([types]), data.astype(object)]).to_csv(experiment.dataset_csv, index=False)
    return data


def _write_vae(model_dir: str, metrics_csv: str, train_config: dict, dead_dims: int) -> None:
    """The files the training step leaves for the run it chose: metrics (run 1, beta_ok) and train_config.json.

    Args:
        model_dir (str): The folder of the checkpoints (vae_run1_vae.pth is already there).
        metrics_csv (str): The run_metrics.csv to write.
        train_config (dict): The column lists.
        dead_dims (int): The dead dimensions recorded by the training.
    """
    pd.DataFrame([{"run": 1, "seed": 0, "latents_file": f"{model_dir}/latents/latents_run1.npy", "beta_ok": True,
                   "score": 1.0, "dead_dims": dead_dims}]).to_csv(metrics_csv, index=False)
    with open(f"{model_dir}/train_config.json", "w", encoding="utf-8") as f:
        json.dump(train_config, f)


@pytest.fixture
def experiment(tmp_path: Path) -> Experiment:
    """A tiny experiment folder with a processed dataset and one trained run of each VAE.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).

    Returns:
        Experiment: The experiment.
    """
    exp = Experiment(tmp_path / "experiment")
    exp.create()
    data = _write_dataset(exp, np.random.default_rng(0))
    x_cat, x_ord = data[CAT].to_numpy(np.int64), data[ORD].to_numpy(np.int64)
    torch.manual_seed(0)
    with contextlib.redirect_stdout(io.StringIO()):
        train_categorical(x_cat, x_ord, [2, 3], [4], out_prefix=f"{exp.vae_cat_models}/vae_run1", emb_dim=4,
                          beta_error_sign="target_minus_kld", **COMMON)
        train_continuous(data[CONT].to_numpy(np.float32), out_prefix=f"{exp.vae_cont_models}/vae_run1",
                         n_gmm_components=2, mean_anchor_weight=0.0, gumbel_tau=1.0, quantile_loss_weight=0.0,
                         quantile_tail_share=0.1, quantile_tail_boost=3.0, **COMMON)
    _write_vae(exp.vae_cat_models, exp.vae_cat_metrics, {"continuous_cols": [], "cat_cols": CAT, "ord_cols": ORD}, 1)
    _write_vae(exp.vae_cont_models, exp.vae_cont_metrics, {"continuous_cols": CONT, "cat_cols": [], "ord_cols": []}, 2)
    return exp


def _run(experiment: Experiment, overrides: list[str] | None = None) -> dict:
    """Run evaluate_latents with the fixture config and return what it saved.

    Args:
        experiment (Experiment): The tiny experiment.
        overrides (list[str] | None): --set overrides of the config.

    Returns:
        dict: The content of latent_scores.json.
    """
    cfg: Config = load_config(str(FIXTURE), ["input.patient_id_name=patient_id", *(overrides or [])])
    with contextlib.redirect_stdout(io.StringIO()):
        evaluate_latents(cfg, experiment)
    with open(experiment.latent_scores, encoding="utf-8") as f:
        return json.load(f)


def test_evaluate_latents_saves_both_vaes(experiment: Experiment) -> None:
    """latent_scores.json has the two VAEs, their run, size, threshold and one row per dimension.

    Args:
        experiment (Experiment): The tiny experiment.
    """
    saved = _run(experiment)
    assert [v["vae"] for v in saved["vaes"]] == ["Categorical VAE", "Continuous VAE"]
    for vae, training_dead in zip(saved["vaes"], (1, 2)):
        assert vae["run"] == 1 and vae["patients"] == N and vae["dimensions"] == 4
        assert vae["dead_dim_threshold"] == 0.05                     # the fixture's vae.*_score.dead_dim_threshold
        assert [r["dim"] for r in vae["rows"]] == [0, 1, 2, 3]
        assert vae["dead_dims"] == sum(r["dead"] for r in vae["rows"]) == 4 - vae["active_dims"]
        assert vae["training_dead_dims"] == training_dead            # read from run_metrics.csv
        assert vae["mean_kl"] == pytest.approx(np.mean([r["kl"] for r in vae["rows"]]))


def test_the_categorical_means_are_those_the_training_saves(experiment: Experiment, tmp_path: Path) -> None:
    """The step feeds the encoder exactly as the training does: its mu equals encode_dataset_and_save's file.

    Args:
        experiment (Experiment): The tiny experiment.
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    from deepsynth.evaluation.latents import encode_categorical
    from deepsynth.vae_cat.model import TabVAE
    from deepsynth.utils.vae_rebuild import load_state_dict_checked, read_sizes

    run, mu, _ = encode_categorical(experiment)
    state = torch.load(f"{experiment.vae_cat_models}/vae_run1_vae.pth", map_location="cpu")
    model = TabVAE(n_num=0, cat_cardinalities=[2, 3], ord_cardinalities=[4], **read_sizes(state))
    load_state_dict_checked(model, state)
    data = pd.read_csv(experiment.dataset_csv).iloc[1:]
    out = tmp_path / "latents.npy"
    encode_dataset_and_save(model, data[CAT].to_numpy(np.int64), data[ORD].to_numpy(np.int64), out_file=str(out),
                            device="cpu")
    assert run == 1 and np.array_equal(mu, np.load(out))


@pytest.mark.parametrize("threshold, dead", [("0", 0), ("1000000", 4)])
def test_the_threshold_comes_from_the_config(experiment: Experiment, threshold: str, dead: int) -> None:
    """vae.*_score.dead_dim_threshold decides which dimensions are dead (0: none, huge: all).

    Args:
        experiment (Experiment): The tiny experiment.
        threshold (str): The threshold set on the command line.
        dead (int): The expected number of dead dimensions of each VAE.
    """
    saved = _run(experiment, [f"vae.categorical_score.dead_dim_threshold={threshold}",
                              f"vae.continuous_score.dead_dim_threshold={threshold}"])
    assert [v["dead_dims"] for v in saved["vaes"]] == [dead, dead]


def test_a_missing_training_is_named_with_its_step(experiment: Experiment) -> None:
    """Without the metrics of the continuous VAE, the step stops and names the step that writes them.

    Args:
        experiment (Experiment): The tiny experiment.
    """
    Path(experiment.vae_cont_metrics).unlink()
    with pytest.raises(FileNotFoundError, match="run_metrics.csv not found: it is written by the step "
                                                "train_continuous_vae"):
        _run(experiment)


def test_the_report_section_shows_the_saved_scores(experiment: Experiment) -> None:
    """The 'Latent spaces of the VAEs' table shows the saved numbers, and the chart is embedded.

    Args:
        experiment (Experiment): The tiny experiment.
    """
    saved = _run(experiment)
    section = _latents_section_html(saved)
    cells = [c for c in section.split("<td class='num'>")[1:]]
    values = [c[:c.index("<")] for c in cells]
    assert values == [cell for v in saved["vaes"] for cell in (
        str(v["dimensions"]), str(v["active_dims"]), str(v["dead_dims"]), f"{v['dead_dim_threshold']:g}",
        str(v["training_dead_dims"]), f"{v['mean_kl']:.3f}", f"{min(r['kl'] for r in v['rows']):.4f}")]
    assert 'src="data:image/png;base64,' in section
