"""Quality at each stage of the pipeline: the fidelity scores of every table the pipeline decodes.

The pipeline decodes five tables. Four rebuild the real patients from their own latents (the checks
of the two VAEs, of the baseline without fusion and of the fusion); the last one holds the new,
synthetic patients. evaluate_fidelity scores only the last one. This step scores all five with the
same functions (marginal, structural and global fidelity, see deepsynth.evaluation.fidelity), so a
loss of quality in the final table can be traced to the stage where it appears.

The table of one VAE holds only the columns of that VAE: it gets the marginal score of its column
type, and n/a for the scores that need every column (correlations, MMD, Frechet distance).

The scores are printed (they are in the step's log) and saved in diffusion/stage_scores.json, which
the HTML report shows. Alone:

    python -m deepsynth.evaluation.stages --config <run config> --experiment experiments/<folder>
"""

import json
import os
from pathlib import Path

import pandas as pd

from deepsynth.config import Config
from deepsynth.evaluation.fidelity import (global_fidelity, load_synthetic, load_typed_real, marginal_fidelity,
                                           structural_fidelity)
from deepsynth.experiment import Experiment, run_from_command_line

# Each stage: its label, the Experiment attribute naming its table, and the step that writes the table.
STAGES = [
    ("Categorical VAE", "vae_cat_reconstructed", "check_categorical_vae"),
    ("Continuous VAE", "vae_cont_reconstructed", "check_continuous_vae"),
    ("Both VAEs, no fusion", "baseline_reconstructed", "check_baseline"),
    ("With fusion", "joint_reconstructed", "check_fusion"),
    ("Final synthetic data", "synthetic_csv", "decode_synthetic"),
]


def stage_tables(experiment: Experiment) -> list[tuple[str, str, str]]:
    """The table of every stage, in the order of the pipeline.

    Args:
        experiment (Experiment): The experiment folder.

    Returns:
        list[tuple[str, str, str]]: (label, path of the table, step that writes it) for each stage.
    """
    return [(label, getattr(experiment, attribute), step) for label, attribute, step in STAGES]


def covered_columns(header: list[str], typed_cols: list[str], kind: str, path: str) -> list[str]:
    """The columns of one type that a table holds: all of them or none of them.

    Args:
        header (list[str]): The columns of the table.
        typed_cols (list[str]): The columns of this type in the real data, in their order.
        kind (str): The type, for the error message ("continuous" or "categorical/ordinal").
        path (str): The table, for the error message.

    Returns:
        list[str]: typed_cols if the table holds them all, [] if it holds none.

    Raises:
        ValueError: If the table holds only some of them (its marginal mean would not be comparable).
    """
    present = [c for c in typed_cols if c in header]
    if present and len(present) < len(typed_cols):
        missing = [c for c in typed_cols if c not in header]
        raise ValueError(f"{path} holds only some of the {kind} columns of the real data; missing: {missing[:10]}")
    return present


def load_stage_table(path: str, real_columns: list[str], continuous_cols: list[str], ordinal_cols: list[str],
                     nominal_cols: list[str]) -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    """Read the table of one stage, with only the columns of the real data it holds.

    The table is read as the synthetic table is (load_synthetic: a type row, if any, is dropped and -1
    becomes missing in the categorical/ordinal columns); its continuous columns are parsed as numbers.

    Args:
        path (str): The table.
        real_columns (list[str]): The columns of the real data, in their order.
        continuous_cols (list[str]): The continuous columns of the real data.
        ordinal_cols (list[str]): The ordinal columns of the real data.
        nominal_cols (list[str]): The nominal columns of the real data.

    Returns:
        tuple[pd.DataFrame, list[str], list[str], list[str]]: The table, and its continuous, ordinal
            and nominal columns.

    Raises:
        ValueError: If the table holds no column of the real data, or only some columns of one type.
    """
    header = pd.read_csv(path, nrows=0).columns.tolist()
    continuous = covered_columns(header, continuous_cols, "continuous", path)
    categorical = covered_columns(header, ordinal_cols + nominal_cols, "categorical/ordinal", path)
    if not continuous and not categorical:
        raise ValueError(f"{path} holds no column of the real data")
    ordinal = [c for c in ordinal_cols if c in categorical]
    nominal = [c for c in nominal_cols if c in categorical]

    columns = [c for c in real_columns if c in continuous or c in categorical]
    table = load_synthetic(path, columns, categorical_cols=categorical)
    for c in continuous:
        table[c] = pd.to_numeric(table[c], errors="coerce")   # a table with a type row is read as text
    return table, continuous, ordinal, nominal


def _mean_of(marginal_summary: pd.DataFrame, kind: str) -> float | None:
    """The mean marginal distance of one column type.

    Args:
        marginal_summary (pd.DataFrame): The summary of marginal_fidelity (index "categorical", "continuous").
        kind (str): "categorical" or "continuous".

    Returns:
        float | None: The mean, None if the table has no column of this type.
    """
    return float(marginal_summary.loc[kind, "mean"]) if kind in marginal_summary.index else None


def score_stage(real: pd.DataFrame, table: pd.DataFrame, continuous_cols: list[str], ordinal_cols: list[str],
                nominal_cols: list[str], every_column: bool) -> dict[str, float | int | None]:
    """The fidelity scores of one stage's table against the real data.

    The names are those of the fidelity table (see deepsynth.evaluation.fidelity.fidelity_table).

    Args:
        real (pd.DataFrame): The real data (as load_typed_real gives it).
        table (pd.DataFrame): The table of the stage (as load_stage_table gives it).
        continuous_cols (list[str]): The continuous columns of the table.
        ordinal_cols (list[str]): The ordinal columns of the table.
        nominal_cols (list[str]): The nominal columns of the table.
        every_column (bool): Whether the table holds every column of the real data. If not, the scores
            that need every column (correlations, MMD, Frechet distance) are None.

    Returns:
        dict[str, float | int | None]: rows, categorical_jsd, continuous_wasserstein, correlation_frobenius,
            correlation_frobenius_normalized, mmd2_rbf, frechet_distance, fid_n_components (unrounded).
    """
    categorical_cols = ordinal_cols + nominal_cols
    _, marginal = marginal_fidelity(real, table, continuous_cols, categorical_cols)
    scores: dict[str, float | int | None] = {
        "rows": int(len(table)),
        "categorical_jsd": _mean_of(marginal, "categorical"),        # mean over the categorical and ordinal columns
        "continuous_wasserstein": _mean_of(marginal, "continuous"),   # mean over the continuous columns
        "correlation_frobenius": None,
        "correlation_frobenius_normalized": None,
        "mmd2_rbf": None,
        "frechet_distance": None,
        "fid_n_components": None,
    }
    if every_column:
        _, _, structural = structural_fidelity(real, table, continuous_cols, ordinal_cols, nominal_cols)
        global_ = global_fidelity(real, table, continuous_cols, categorical_cols)
        scores.update({
            "correlation_frobenius": float(structural["frobenius_norm"]),
            "correlation_frobenius_normalized": float(structural["frobenius_norm_normalized"]),
            "mmd2_rbf": float(global_["mmd2_rbf"]),
            "frechet_distance": float(global_["frechet_distance"]),
            "fid_n_components": int(global_["fid_n_components"]),
        })
    return scores


def evaluate_stages(cfg: Config, experiment: Experiment) -> None:
    """Score the table of every stage against the real data, to find where the quality is lost.

    The scores are printed (they are in the step's log) and saved in diffusion/stage_scores.json.

    Args:
        cfg (Config): The run config (not used: every input is a file of the experiment).
        experiment (Experiment): The experiment folder (reads the processed dataset and the five decoded tables).

    Raises:
        FileNotFoundError: If a table is missing (the message names the step that writes it).
        ValueError: If a table holds only some columns of one type, or no column of the real data.
    """
    real_csv = experiment.dataset_csv
    scores_json = experiment.stage_scores
    tables = stage_tables(experiment)

    for _, path, step in tables:   # every table exists before the first score is computed
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{path} not found: it is written by the step {step}")

    real, continuous_cols, ordinal_cols, nominal_cols = load_typed_real(real_csv)
    n_typed = len(continuous_cols) + len(ordinal_cols) + len(nominal_cols)
    stages = []
    for label, path, _ in tables:
        table, continuous, ordinal, nominal = load_stage_table(path, real.columns.tolist(), continuous_cols,
                                                               ordinal_cols, nominal_cols)
        every_column = len(continuous) + len(ordinal) + len(nominal) == n_typed
        scores = score_stage(real, table, continuous, ordinal, nominal, every_column)
        stages.append({"stage": label, "table": Path(path).relative_to(experiment.root).as_posix(), **scores})
        print(f"{label}: {path} ({len(table)} rows, {len(continuous)} continuous, "
              f"{len(ordinal) + len(nominal)} categorical/ordinal columns)")

    shown = ["rows", "categorical_jsd", "continuous_wasserstein", "correlation_frobenius_normalized",
             "mmd2_rbf", "frechet_distance"]
    print(f"\n=== Quality at each stage (real: {len(real)} rows; lower is better) ===")
    print(pd.DataFrame(stages).set_index("stage")[shown].to_string())

    with open(scores_json, "w", encoding="utf-8") as f:
        json.dump({"real_rows": int(len(real)), "stages": stages}, f, indent=2)
    print(f"\nScores of each stage saved to {scores_json}")


if __name__ == "__main__":
    run_from_command_line(evaluate_stages)
