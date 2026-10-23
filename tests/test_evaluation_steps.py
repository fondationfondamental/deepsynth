"""The two evaluation steps save their scores, and the report shows exactly those scores.

Runs evaluate_fidelity, evaluate_privacy and write_report on a tiny experiment folder: a processed
dataset (type row first, -1 = missing) and a synthetic table, both written for the test.
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from deepsynth.config import Config, load_config
from deepsynth.evaluation.fidelity import (evaluate_fidelity, global_fidelity, load_synthetic, load_typed_real,
                                           marginal_fidelity, structural_fidelity)
from deepsynth.evaluation.privacy import evaluate_privacy
from deepsynth.experiment import Experiment
from deepsynth.report.generate import _evaluation_section_html, write_report

FIXTURE = Path(__file__).parent / "fixtures" / "pipeline.config.yaml"
TYPES = {"patient_id": "", "age": "continue", "score": "continue", "sex": "cat", "site": "cat", "grade": "ord"}


def _table(rng: np.random.Generator, n: int) -> pd.DataFrame:
    """A table in the encoded layout: an id, continuous floats, category codes with about 30 % of -1.

    Args:
        rng (np.random.Generator): Random numbers.
        n (int): Number of rows.

    Returns:
        pd.DataFrame: The table.
    """
    df = pd.DataFrame({"patient_id": np.arange(1, n + 1), "age": rng.normal(40, 10, n), "score": rng.normal(0, 1, n),
                       "sex": rng.integers(0, 2, n), "site": rng.integers(0, 4, n), "grade": rng.integers(0, 3, n)})
    for c in ("sex", "site", "grade"):
        df.loc[rng.random(n) < 0.3, c] = -1
    return df


@pytest.fixture
def experiment(tmp_path: Path) -> Experiment:
    """A tiny experiment folder with its processed dataset and its synthetic table.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).

    Returns:
        Experiment: The experiment.
    """
    exp = Experiment(tmp_path / "experiment")
    exp.create()
    rng = np.random.default_rng(0)
    real, synth = _table(rng, 60), _table(rng, 60)
    pd.concat([pd.DataFrame([TYPES]), real.astype(object)]).to_csv(exp.dataset_csv, index=False)
    synth.drop(columns="patient_id").to_csv(exp.synthetic_csv, index=False)
    return exp


@pytest.fixture
def cfg() -> Config:
    """The fixture config, with the patient id of the test tables.

    Returns:
        Config: The config.
    """
    return load_config(str(FIXTURE), ["input.patient_id_name=patient_id"])


def _read(path: str) -> dict:
    """A JSON file.

    Args:
        path (str): Its path.

    Returns:
        dict: Its content.
    """
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def test_evaluate_fidelity_saves_its_scores(experiment: Experiment, cfg: Config) -> None:
    """fidelity_scores.json holds exactly the scores the fidelity functions give.

    Args:
        experiment (Experiment): The tiny experiment.
        cfg (Config): The config.
    """
    evaluate_fidelity(cfg, experiment)
    saved = _read(experiment.fidelity_scores)

    real, continuous, ordinal, nominal = load_typed_real(experiment.dataset_csv)
    synth = load_synthetic(experiment.synthetic_csv, real.columns.tolist(), categorical_cols=ordinal + nominal)
    _, marginal = marginal_fidelity(real, synth, continuous, ordinal + nominal)
    _, _, structural = structural_fidelity(real, synth, continuous, ordinal, nominal)
    global_ = global_fidelity(real, synth, continuous, ordinal + nominal)
    assert saved["real_rows"] == 60 and saved["synthetic_rows"] == 60
    assert saved["categorical_jsd"] == marginal.loc["categorical", "mean"]
    assert saved["continuous_wasserstein"] == marginal.loc["continuous", "mean"]
    assert saved["correlation_frobenius_normalized"] == structural["frobenius_norm_normalized"]
    assert saved["mmd2_rbf"] == global_["mmd2_rbf"] and saved["frechet_distance"] == global_["frechet_distance"]


def test_evaluate_privacy_saves_its_scores_with_the_config_settings(experiment: Experiment) -> None:
    """privacy_scores.json follows the privacy settings of the config, and the same run gives the same scores.

    Args:
        experiment (Experiment): The tiny experiment.
    """
    cfg = load_config(str(FIXTURE), ["input.patient_id_name=patient_id", "privacy.holdout_frac=0.25"])
    evaluate_privacy(cfg, experiment)
    first = _read(experiment.privacy_scores)
    evaluate_privacy(cfg, experiment)
    assert _read(experiment.privacy_scores) == first                     # deterministic for a given seed
    assert first["holdout_rows"] == 15 and first["reference_rows"] == 45    # 25 % of the 60 real rows held out
    assert first["attacker_advantage"] == 2 * (first["attack_auc_mean"] - 0.5)
    assert 0 <= first["exact_match_rate"] <= 1 and 0 <= first["close_to_real_share"] <= 1


def test_the_report_shows_the_saved_scores(experiment: Experiment, cfg: Config) -> None:
    """After the three steps, the report's 'Fidelity and privacy' tables show the saved scores.

    Args:
        experiment (Experiment): The tiny experiment.
        cfg (Config): The config.
    """
    evaluate_fidelity(cfg, experiment)
    evaluate_privacy(cfg, experiment)
    write_report(cfg, experiment)
    page = Path(experiment.report_html).read_text(encoding="utf-8")
    fidelity, privacy = _read(experiment.fidelity_scores), _read(experiment.privacy_scores)
    section = page[page.index('<section id="evaluation">'):page.index('<section id="scores">')]
    cells = re.findall(r"<td class='num'>([^<]+)</td>", section)
    assert cells == [
        f"{fidelity['synthetic_rows']:,}", f"{fidelity['categorical_jsd']:.3f}", f"{fidelity['continuous_wasserstein']:.3f}",
        f"{fidelity['correlation_frobenius_normalized']:.3f}", f"{fidelity['mmd2_rbf']:.4f}",
        f"{fidelity['frechet_distance']:.3f}",
        f"{100 * privacy['exact_match_rate']:.2f}", f"{100 * privacy['close_to_real_share']:.3f}",
        f"{privacy['dcr_synthetic_median']:.2f}", f"{privacy['dcr_holdout_median']:.2f}",
        f"{privacy['nndr_synthetic_median']:.4f}", f"{privacy['attack_auc_mean']:.4f}",
        f"{privacy['attacker_advantage']:.4f}",
    ]


def test_a_missing_score_is_shown_as_not_available() -> None:
    """A score the data has no value for (no categorical column) is shown as n/a, not as an error."""
    fidelity = {"real_rows": 5, "synthetic_rows": 5, "categorical_jsd": None, "continuous_wasserstein": 0.1,
                "correlation_frobenius_normalized": 0.2, "mmd2_rbf": 0.01, "frechet_distance": 1.5, "fid_n_components": 2}
    privacy = {"reference_rows": 4, "holdout_rows": 1, "exact_match_rate": 0.0, "close_to_real_share": 0.0,
               "dcr_synthetic_median": 1.0, "dcr_holdout_median": 1.0, "nndr_synthetic_median": 0.9,
               "attack_auc_mean": 0.5, "attacker_advantage": 0.0}
    assert "<td class='num'>n/a</td>" in _evaluation_section_html(fidelity, privacy)


def test_the_report_needs_the_evaluation_steps_first(experiment: Experiment, cfg: Config) -> None:
    """Without the saved scores (evaluation steps not run), the report stops and names the missing file.

    Args:
        experiment (Experiment): The tiny experiment.
        cfg (Config): The config.
    """
    with pytest.raises(FileNotFoundError, match="fidelity_scores.json"):
        write_report(cfg, experiment)


@pytest.mark.parametrize("override, problem", [
    ("privacy.holdout_frac=0", "privacy.holdout_frac"),
    ("privacy.holdout_frac=1.0", "privacy.holdout_frac"),
    ("privacy.k_density=1", "privacy.k_density"),
    ("privacy.n_shadow_splits=0", "privacy.n_shadow_splits"),
])
def test_invalid_privacy_settings_are_refused(override: str, problem: str, capsys: pytest.CaptureFixture[str]) -> None:
    """An invalid privacy setting stops the config with a message naming it.

    Args:
        override (str): A --set override.
        problem (str): The key the message must name.
        capsys (pytest.CaptureFixture[str]): pytest fixture.
    """
    with pytest.raises(SystemExit, match=problem):
        load_config(str(FIXTURE), [override])


def test_the_privacy_section_is_required(tmp_path: Path) -> None:
    """A config without the privacy section is refused (every key is required).

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    raw = yaml.safe_load(FIXTURE.read_text(encoding="utf-8"))
    del raw["privacy"]
    path = tmp_path / "no_privacy.config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(SystemExit, match="privacy.holdout_frac"):
        load_config(str(path))
