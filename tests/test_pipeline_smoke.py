"""Smoke test: the whole pipeline runs from start to end on a tiny fake dataset.

It runs the real run_pipeline.py, the way a user does, with tiny settings (a few epochs, one value
per search grid, a few hundred diffusion steps), so a broken call, a missing name or a crash in any
of the 22 steps fails here in about 30 seconds, not hours into a real run. It checks that it runs,
not the quality of the results. It runs with every pytest; to skip it: pytest -m "not slow".
"""

import subprocess
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "pipeline.config.yaml"
N_PATIENTS = 150

# Tiny settings, on top of the fixture config: (section path, key) -> value
TINY = {
    ("run",): {"name": "smoke"},
    ("preprocessing", "quantile_transformer"): {"n_quantiles": 100},
    ("vae", "categorical_search"): {"z_dim": [8], "target_kld": [2.0], "beta_max": [0.5], "Kp": [0.01], "Ki": [0.001],
                                    "corr_ssim_weight": [0.0], "emb_dim": [3], "batch_size": [64], "epochs": [3],
                                    "hidden_dim": [32]},
    ("vae", "categorical_fallback"): {"z_dim": 8, "batch_size": 64, "epochs": 3, "hidden_dim": 32},
    ("vae", "categorical_training"): {"patience": 2, "final_runs": 2},
    ("vae", "continuous_search"): {"z_dim": [8], "target_kld": [1.5], "beta_max": [0.5], "Kp": [0.01], "Ki": [0.001],
                                   "corr_ssim_weight": [0.0], "batch_size": [64], "epochs": [3], "hidden_dim": [32]},
    ("vae", "continuous_fallback"): {"z_dim": 8, "batch_size": 64, "epochs": 3, "hidden_dim": 32},
    ("vae", "continuous_training"): {"patience": 2, "final_runs": 2, "gmm_components": 2},
    ("fusion",): {"hidden_dim": 32, "nhead": 2, "token_dim": 8, "max_tokens": 8, "epochs": 2, "batch_size": 64},
    ("diffusion", "search"): {"steps": [200], "num_timesteps": [50], "lr": [1e-3], "scheduler": ["linear"],
                              "hidden_layers": [[32, 32]]},
    ("diffusion", "fallback"): {"steps": 200, "num_timesteps": 50, "hidden_layers": [32, 32]},
    ("diffusion",): {"num_samples": "real", "batch_size": 64, "sample_batch_size": 500},
    ("report",): {"max_pairs": 5, "accuracy_max_pairs": 100, "accuracy_max_triples": 50, "discriminator_folds": 3},
    ("privacy",): {"n_shadow_splits": 2},
}


def _fake_columns(n: int, seed: int) -> dict[str, tuple[str, np.ndarray | list[str]]]:
    """Fake patient columns: name -> (type, values as text). The id has no type; some values are missing.

    sex and arm are the conditioning columns of the fixture config.

    Args:
        n (int): Number of patients.
        seed (int): Seed of the values.

    Returns:
        dict[str, tuple[str, np.ndarray | list[str]]]: The columns.
    """
    rng = np.random.default_rng(seed)
    return {
        "usubjid": ("", [f"P{i:04d}" for i in range(n)]),
        "sex": ("cat", rng.choice(["F", "M"], n)),
        "arm": ("cat", rng.choice(["A", "B", "C"], n)),
        "smoker": ("cat", rng.choice(["yes", "no", ""], n, p=[0.3, 0.6, 0.1])),
        "diagnosis": ("cat", rng.choice(["d1", "d2", "d3", "d4"], n)),
        "severity": ("ord", rng.integers(0, 4, n).astype(str)),
        "sleep": ("ord", rng.choice(["0", "1", "2", ""], n, p=[0.3, 0.3, 0.3, 0.1])),
        "age": ("continue", np.round(rng.normal(40, 12, n), 1).astype(str)),
        "bmi": ("continue", np.round(rng.normal(25, 4, n), 2).astype(str)),
        "score": ("continue", np.where(rng.random(n) < 0.1, "", np.round(rng.normal(10, 3, n), 2).astype(str))),
        "dose": ("continue", np.round(rng.gamma(2, 50, n), 1).astype(str)),
    }


def _write_csv(path: Path, columns: dict, with_types: bool = True) -> None:
    """Write columns as an input CSV: row 1 = names, row 2 = types (if with_types), then the rows.

    Args:
        path (Path): The CSV to write.
        columns (dict): name -> (type, values), as _fake_columns gives them.
        with_types (bool): Whether to write the type row.
    """
    names = list(columns)
    n = len(columns[names[0]][1])
    rows = [names] + ([[columns[c][0] for c in names]] if with_types else [])
    rows += [[str(columns[c][1][i]) for c in names] for i in range(n)]
    path.write_text("\n".join(",".join(r) for r in rows) + "\n", encoding="utf-8")


def _single_input(folder: Path) -> dict:
    """A single merged CSV, one row per patient (input.mode single, as schizo).

    Args:
        folder (Path): Where to write it.

    Returns:
        dict: The input section of the config.
    """
    _write_csv(folder / "patients.csv", _fake_columns(N_PATIENTS, seed=0))
    return {"mode": "single", "csv": str(folder / "patients.csv")}


def _tables_input(folder: Path) -> dict:
    """A folder of tables with two visits per patient and a visit table (input.mode tables, as bipolar).

    Visit 2 is kept (input.visit of the fixture: visits.csv, id_visit == 2, key column visitnum). The
    rows of visit 1 hold other values. The patient ids are text ("P0000"), so they are compared as text.

    Args:
        folder (Path): Where to write the tables.

    Returns:
        dict: The input section of the config.
    """
    tables = folder / "tables"
    tables.mkdir()
    ids = [f"P{i:04d}" for i in range(N_PATIENTS)]            # text ids (numeric ids: tests/test_visit_filter.py)
    visits = {"usubjid": ("", ids + ids), "visitnum": ("", ["1"] * N_PATIENTS + ["2"] * N_PATIENTS),
              "id_visit": ("", ["1"] * N_PATIENTS + ["2"] * N_PATIENTS)}
    _write_csv(tables / "visits.csv", visits, with_types=False)
    both = {name: (kind, list(v1) + list(v2)) for (name, (kind, v1)), (_, (_, v2))
            in zip(_fake_columns(N_PATIENTS, seed=1).items(), _fake_columns(N_PATIENTS, seed=0).items())}
    both["usubjid"] = ("", ids + ids)
    keys = {"usubjid": both["usubjid"], "visitnum": ("", visits["visitnum"][1])}
    first = ["sex", "arm", "smoker", "age", "bmi"]                     # split the columns over two tables
    _write_csv(tables / "demography.csv", {**keys, **{c: both[c] for c in first}})
    _write_csv(tables / "clinical.csv", {**keys, **{c: v for c, v in both.items() if c not in first and c != "usubjid"}})
    return {"mode": "tables", "dir": str(tables)}


def _tiny_config(path: Path, input_section: dict) -> None:
    """Write the fixture config with the tiny settings and the given input.

    Args:
        path (Path): The config to write.
        input_section (dict): Keys of the input section (mode, csv or dir).
    """
    cfg = yaml.safe_load(FIXTURE.read_text(encoding="utf-8"))
    cfg["input"].update({"patient_id_prefix": "usubjid", "patient_id_name": "patient_id", **input_section})
    for section, values in TINY.items():
        node = cfg
        for key in section:
            node = node[key]
        node.update(values)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


@pytest.mark.slow
@pytest.mark.parametrize("make_input", [_single_input, _tables_input], ids=["single_csv", "tables_with_visits"])
def test_the_whole_pipeline_runs_on_a_tiny_dataset(make_input: Callable[[Path], dict], tmp_path: Path) -> None:
    """run_pipeline.py runs its 23 steps on fake data and writes the synthetic table, the scores and the report.

    Args:
        make_input (Callable[[Path], dict]): Writes the fake input and gives the input section of the config.
        tmp_path (Path): Temporary folder (pytest fixture); the experiment folder is created in it.
    """
    config = tmp_path / "smoke.config.yaml"
    _tiny_config(config, make_input(tmp_path))

    done = subprocess.run([sys.executable, str(ROOT / "run_pipeline.py"), "--config", str(config)],
                          cwd=tmp_path, capture_output=True, text=True, timeout=1800)
    assert done.returncode == 0, f"the pipeline failed:\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}"

    experiments = list((tmp_path / "experiments").iterdir())
    assert len(experiments) == 1
    exp = experiments[0]
    logs = sorted(p.stem for p in (exp / "logs").glob("*.log"))
    assert len(logs) == 23, logs
    for name in ("synthetic_data_full.csv", "synthetic_data_decoded.csv", "fidelity_scores.json",
                 "stage_scores.json", "tail_scores.json", "tail_report.html", "latent_scores.json", "privacy_scores.json", "report.html"):
        assert (exp / "diffusion" / name).is_file(), name
    processed = pd.read_csv(exp / "processed" / "dataset.csv", low_memory=False)
    assert len(processed) - 1 == N_PATIENTS                     # one row per patient (type row first): one visit kept
    assert len(pd.read_csv(exp / "diffusion" / "synthetic_data_full.csv")) == N_PATIENTS   # num_samples: real
    report = (exp / "diffusion" / "report.html").read_text(encoding="utf-8")
    assert "Fidelity and privacy" in report and "Quality at each stage" in report
    assert "Latent spaces of the VAEs" in report and "Extreme values (tails)" in report
    assert "Preprocessing: normal score of each column" in report
    assert (exp / "processed" / "normal_scores.json").is_file()
