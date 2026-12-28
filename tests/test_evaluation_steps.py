"""The three evaluation steps save their scores, and the report shows exactly those scores.

Runs evaluate_fidelity, evaluate_stages, evaluate_privacy and write_report on a tiny experiment folder:
a processed dataset (type row first, -1 = missing), the four tables the checks decode (the two VAE
tables with a type row, as the checks write them) and a synthetic table, all written for the test.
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
from deepsynth.evaluation.stages import evaluate_stages
from deepsynth.evaluation.tails import tail_scores
from deepsynth.experiment import Experiment
from deepsynth.report.generate import _evaluation_section_html, _stages_section_html, write_report

FIXTURE = Path(__file__).parent / "fixtures" / "pipeline.config.yaml"
TYPES = {"patient_id": "", "age": "continue", "score": "continue", "sex": "cat", "site": "cat", "grade": "ord"}
CONTINUOUS, CATEGORICAL = ["age", "score"], ["sex", "site", "grade"]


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


def _with_type_row(df: pd.DataFrame) -> pd.DataFrame:
    """A table with the type of each column as its first row, as the two VAE checks write it.

    Args:
        df (pd.DataFrame): The table.

    Returns:
        pd.DataFrame: The type row, then the rows of the table.
    """
    return pd.concat([pd.DataFrame([{c: TYPES[c] for c in df.columns}]), df.astype(object)])


@pytest.fixture
def experiment(tmp_path: Path) -> Experiment:
    """A tiny experiment folder with its processed dataset, the four tables of the checks and the synthetic table.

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
    _with_type_row(_table(rng, 60)[CATEGORICAL]).to_csv(exp.vae_cat_reconstructed, index=False)
    _with_type_row(_table(rng, 60)[CONTINUOUS]).to_csv(exp.vae_cont_reconstructed, index=False)
    _table(rng, 60).drop(columns="patient_id").to_csv(exp.baseline_reconstructed, index=False)
    _table(rng, 60).drop(columns="patient_id").to_csv(exp.joint_reconstructed, index=False)
    _write_latent_scores(exp)
    _write_tail_scores(exp)
    return exp


def _write_latent_scores(experiment: Experiment) -> None:
    """A latent_scores.json as evaluate_latents writes it (this tiny folder has no trained VAE to check).

    Args:
        experiment (Experiment): The experiment folder.
    """
    def vae(label: str, kls: list[float]) -> dict:
        rows = [{"dim": d, "mean_mu": 0.0, "spread_mu": 1.0, "mean_sigma": 0.5, "kl": kl, "dead": kl < 0.05}
                for d, kl in enumerate(kls)]
        dead = sum(r["dead"] for r in rows)
        return {"vae": label, "run": 1, "patients": 60, "dimensions": len(rows), "dead_dim_threshold": 0.05,
                "active_dims": len(rows) - dead, "dead_dims": dead, "training_dead_dims": dead,
                "mean_kl": float(np.mean(kls)), "rows": rows}

    with open(experiment.latent_scores, "w", encoding="utf-8") as f:
        json.dump({"vaes": [vae("Categorical VAE", [1.2, 0.01]), vae("Continuous VAE", [0.8, 0.6])]}, f)


def _write_tail_scores(experiment: Experiment) -> None:
    """A tail_scores.json as evaluate_tails writes it (this tiny folder has no raw input to read).

    The real values stand in for the unclipped input; the stage tables are those of the folder.

    Args:
        experiment (Experiment): The experiment folder.
    """
    real, _, ordinal, _ = load_typed_real(experiment.dataset_csv)
    stages = [("Preprocessing (real, clipped)", "processed/dataset.csv", real[CONTINUOUS]),
              ("Final synthetic data", "diffusion/synthetic_data_full.csv",
               load_synthetic(experiment.synthetic_csv, CONTINUOUS).astype(float))]
    synthetic = load_synthetic(experiment.synthetic_csv, ordinal, categorical_cols=ordinal)
    settings = load_config(str(FIXTURE)).tails
    with open(experiment.tail_scores, "w", encoding="utf-8") as f:
        json.dump(tail_scores(real[CONTINUOUS], stages, real[ordinal], synthetic[ordinal], settings), f)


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
    """After the evaluation steps, the report's 'Fidelity and privacy' tables show the saved scores.

    Args:
        experiment (Experiment): The tiny experiment.
        cfg (Config): The config.
    """
    evaluate_fidelity(cfg, experiment)
    evaluate_stages(cfg, experiment)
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


def test_evaluate_stages_saves_one_row_per_stage(experiment: Experiment, cfg: Config) -> None:
    """stage_scores.json holds the five stages in the order of the pipeline, with their tables and sizes.

    Args:
        experiment (Experiment): The tiny experiment.
        cfg (Config): The config.
    """
    evaluate_stages(cfg, experiment)
    saved = _read(experiment.stage_scores)
    assert saved["real_rows"] == 60
    assert [(s["stage"], s["table"], s["rows"]) for s in saved["stages"]] == [
        ("Categorical VAE", "vae_cat/reconstructed_cat.csv", 60),            # the type row is not counted
        ("Continuous VAE", "vae_continue/reconstructed_cont.csv", 60),
        ("Both VAEs, no fusion", "joint_latents_nocross/reconstructed_nocross.csv", 60),
        ("With fusion", "joint_latents/reconstructed_joint.csv", 60),
        ("Final synthetic data", "diffusion/synthetic_data_full.csv", 60),
    ]


def test_the_final_stage_has_exactly_the_fidelity_scores(experiment: Experiment, cfg: Config) -> None:
    """The last stage is the synthetic table: its scores are exactly those of evaluate_fidelity.

    Args:
        experiment (Experiment): The tiny experiment.
        cfg (Config): The config.
    """
    evaluate_fidelity(cfg, experiment)
    evaluate_stages(cfg, experiment)
    fidelity, final = _read(experiment.fidelity_scores), _read(experiment.stage_scores)["stages"][-1]
    assert final["rows"] == fidelity["synthetic_rows"]
    for key in ("categorical_jsd", "continuous_wasserstein", "correlation_frobenius", "correlation_frobenius_normalized",
                "mmd2_rbf", "frechet_distance", "fid_n_components"):
        assert final[key] == fidelity[key], key


def test_a_stage_with_every_column_has_the_scores_of_the_fidelity_functions(experiment: Experiment,
                                                                            cfg: Config) -> None:
    """The baseline table (every column, no type row) gets exactly the scores the fidelity functions give.

    Args:
        experiment (Experiment): The tiny experiment.
        cfg (Config): The config.
    """
    evaluate_stages(cfg, experiment)
    baseline = _read(experiment.stage_scores)["stages"][2]

    real, continuous, ordinal, nominal = load_typed_real(experiment.dataset_csv)
    table = load_synthetic(experiment.baseline_reconstructed, real.columns.tolist(), categorical_cols=ordinal + nominal)
    _, marginal = marginal_fidelity(real, table, continuous, ordinal + nominal)
    _, _, structural = structural_fidelity(real, table, continuous, ordinal, nominal)
    global_ = global_fidelity(real, table, continuous, ordinal + nominal)
    assert baseline["categorical_jsd"] == marginal.loc["categorical", "mean"]
    assert baseline["continuous_wasserstein"] == marginal.loc["continuous", "mean"]
    assert baseline["correlation_frobenius_normalized"] == structural["frobenius_norm_normalized"]
    assert baseline["mmd2_rbf"] == global_["mmd2_rbf"] and baseline["frechet_distance"] == global_["frechet_distance"]


@pytest.mark.parametrize("index, path, columns, score, other", [
    (0, "vae_cat_reconstructed", CATEGORICAL, "categorical_jsd", "continuous_wasserstein"),
    (1, "vae_cont_reconstructed", CONTINUOUS, "continuous_wasserstein", "categorical_jsd"),
])
def test_a_vae_table_gets_only_the_marginal_score_of_its_columns(experiment: Experiment, cfg: Config, index: int,
                                                                 path: str, columns: list[str], score: str,
                                                                 other: str) -> None:
    """A VAE table (one column type, type row first) gets the marginal mean of its type, n/a for the rest.

    Args:
        experiment (Experiment): The tiny experiment.
        cfg (Config): The config.
        index (int): The position of the stage.
        path (str): The Experiment attribute of its table.
        columns (list[str]): The columns of the table.
        score (str): The score it gets.
        other (str): The marginal score of the other type, n/a.
    """
    evaluate_stages(cfg, experiment)
    stage = _read(experiment.stage_scores)["stages"][index]

    real, continuous, ordinal, nominal = load_typed_real(experiment.dataset_csv)
    table = pd.read_csv(getattr(experiment, path)).iloc[1:].apply(pd.to_numeric)   # without its type row
    categorical = [c for c in ordinal + nominal if c in columns]
    table[categorical] = table[categorical].where(table[categorical] != -1)
    _, marginal = marginal_fidelity(real, table, [c for c in continuous if c in columns], categorical)
    assert stage[score] == marginal.loc[score.split("_")[0], "mean"]
    assert stage[other] is None
    for key in ("correlation_frobenius", "correlation_frobenius_normalized", "mmd2_rbf", "frechet_distance",
                "fid_n_components"):
        assert stage[key] is None, key


def test_a_missing_table_is_named_with_the_step_that_writes_it(experiment: Experiment, cfg: Config) -> None:
    """Without the table of a stage, the step stops before scoring anything, naming the file and its step.

    Args:
        experiment (Experiment): The tiny experiment.
        cfg (Config): The config.
    """
    Path(experiment.joint_reconstructed).unlink()
    with pytest.raises(FileNotFoundError, match="reconstructed_joint.csv not found: it is written by the step check_fusion"):
        evaluate_stages(cfg, experiment)
    assert not Path(experiment.stage_scores).exists()


def test_a_table_with_only_some_columns_of_a_type_is_refused(experiment: Experiment, cfg: Config) -> None:
    """A table missing one categorical column would give a mean over other columns: it is refused, naming the column.

    Args:
        experiment (Experiment): The tiny experiment.
        cfg (Config): The config.
    """
    table = pd.read_csv(experiment.vae_cat_reconstructed)
    table.drop(columns="site").to_csv(experiment.vae_cat_reconstructed, index=False)
    with pytest.raises(ValueError, match="only some of the categorical/ordinal columns.*site"):
        evaluate_stages(cfg, experiment)


def test_a_table_with_no_column_of_the_real_data_is_refused(experiment: Experiment, cfg: Config) -> None:
    """A table that holds none of the real columns cannot be scored.

    Args:
        experiment (Experiment): The tiny experiment.
        cfg (Config): The config.
    """
    pd.DataFrame({"unknown": [1, 2, 3]}).to_csv(experiment.vae_cont_reconstructed, index=False)
    with pytest.raises(ValueError, match="holds no column of the real data"):
        evaluate_stages(cfg, experiment)


def test_the_report_shows_the_stage_scores(experiment: Experiment, cfg: Config) -> None:
    """After the evaluation steps, the report's 'Quality at each stage' table shows the saved scores, n/a where None.

    Args:
        experiment (Experiment): The tiny experiment.
        cfg (Config): The config.
    """
    evaluate_fidelity(cfg, experiment)
    evaluate_stages(cfg, experiment)
    evaluate_privacy(cfg, experiment)
    write_report(cfg, experiment)
    page = Path(experiment.report_html).read_text(encoding="utf-8")
    section = page[page.index('<section id="stages">'):page.index('<section id="variables">')]
    cells = re.findall(r"<td class='num'>([^<]+)</td>", section)

    def shown(x: float | None, fmt: str) -> str:
        return "n/a" if x is None else format(x, fmt)

    assert cells == [cell for s in _read(experiment.stage_scores)["stages"] for cell in (
        f"{s['rows']:,}", shown(s["categorical_jsd"], ".3f"), shown(s["continuous_wasserstein"], ".3f"),
        shown(s["correlation_frobenius_normalized"], ".3f"), shown(s["mmd2_rbf"], ".4f"),
        shown(s["frechet_distance"], ".3f"))]
    assert cells[:6] == ["60", cells[1], "n/a", "n/a", "n/a", "n/a"]   # the categorical VAE: JSD only


def test_the_report_needs_the_stage_scores(experiment: Experiment, cfg: Config) -> None:
    """Without stage_scores.json (evaluate_stages not run), the report stops and names the missing file.

    Args:
        experiment (Experiment): The tiny experiment.
        cfg (Config): The config.
    """
    evaluate_fidelity(cfg, experiment)
    evaluate_privacy(cfg, experiment)
    with pytest.raises(FileNotFoundError, match="stage_scores.json"):
        write_report(cfg, experiment)


def test_the_report_needs_the_latent_scores(experiment: Experiment, cfg: Config) -> None:
    """Without latent_scores.json (evaluate_latents not run), the report stops and names the missing file.

    Args:
        experiment (Experiment): The tiny experiment.
        cfg (Config): The config.
    """
    evaluate_fidelity(cfg, experiment)
    evaluate_stages(cfg, experiment)
    evaluate_privacy(cfg, experiment)
    Path(experiment.latent_scores).unlink()
    with pytest.raises(FileNotFoundError, match="latent_scores.json"):
        write_report(cfg, experiment)


def test_the_report_needs_the_tail_scores(experiment: Experiment, cfg: Config) -> None:
    """Without tail_scores.json (evaluate_tails not run), the report stops and names the missing file.

    Args:
        experiment (Experiment): The tiny experiment.
        cfg (Config): The config.
    """
    evaluate_fidelity(cfg, experiment)
    evaluate_stages(cfg, experiment)
    evaluate_privacy(cfg, experiment)
    Path(experiment.tail_scores).unlink()
    with pytest.raises(FileNotFoundError, match="tail_scores.json"):
        write_report(cfg, experiment)


def test_the_report_shows_the_tail_section(experiment: Experiment, cfg: Config) -> None:
    """After the evaluation steps, the report has the 'Extreme values (tails)' section, linked in the menu,
    with one row per stage of tail_scores.json.

    Args:
        experiment (Experiment): The tiny experiment.
        cfg (Config): The config.
    """
    evaluate_fidelity(cfg, experiment)
    evaluate_stages(cfg, experiment)
    evaluate_privacy(cfg, experiment)
    write_report(cfg, experiment)
    page = Path(experiment.report_html).read_text(encoding="utf-8")
    assert '<a href="#tails">Extreme values</a>' in page
    section = page[page.index('<section id="tails">'):page.index('<section id="latents">')]
    for stage in _read(experiment.tail_scores)["stages"]:
        assert stage["stage"] in section and stage["table"] in section


def test_the_report_shows_the_latent_section(experiment: Experiment, cfg: Config) -> None:
    """After the evaluation steps, the report has the 'Latent spaces of the VAEs' section, linked in the menu.

    Args:
        experiment (Experiment): The tiny experiment.
        cfg (Config): The config.
    """
    evaluate_fidelity(cfg, experiment)
    evaluate_stages(cfg, experiment)
    evaluate_privacy(cfg, experiment)
    write_report(cfg, experiment)
    page = Path(experiment.report_html).read_text(encoding="utf-8")
    assert '<a href="#latents">Latent spaces</a>' in page
    section = page[page.index('<section id="latents">'):page.index('<section id="stages">')]
    cells = re.findall(r"<td class='num'>([^<]+)</td>", section)
    # categorical VAE: 2 dimensions, 1 active, 1 dead (KL 0.01 < 0.05); continuous VAE: 2 active, 0 dead
    assert "Latent spaces of the VAEs" in section
    assert cells[:3] == ["2", "1", "1"] and cells[7:10] == ["2", "2", "0"]


def test_a_stage_name_is_escaped_in_the_report() -> None:
    """The stage and table names are shown as text, not read as HTML."""
    stage = {"stage": "A <b>", "table": "x&y.csv", "rows": 3, "categorical_jsd": None, "continuous_wasserstein": 0.1,
             "correlation_frobenius_normalized": None, "mmd2_rbf": None, "frechet_distance": None}
    section = _stages_section_html({"real_rows": 3, "stages": [stage]})
    assert "A &lt;b&gt;" in section and "x&amp;y.csv" in section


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
