"""Is a score column an exact formula of its item columns? (counts and weights only)

A diagnostic, not a pipeline step: it trains nothing and changes no file of the experiment. A score that is a
formula of other columns does not need to be generated: it can be computed from the generated items, and then it
always agrees with them. Before a score is taken out of the model, its formula must be known exactly (an item can
count twice, a score can be stored only when every item is answered). This script finds and checks it on the input,
read as build_dataset reads it, and writes diagnostics/score_formula.log, one part per score:

    patients     with the score and every item, with the score but an item missing, with every item but no score
    weights      the weight of each item (least squares, one constant for the whole score)
    agreement    share of the patients with everything known whose stored score equals, exactly:
                 the plain sum of the items; the formula with the weights rounded to whole numbers

An agreement of 100 % means that the score can be computed. A lower one means another formula, other items, or
scores that were typed by hand. No value of a patient and no patient id is printed or saved.

The columns do not need a type yet: a column of the input files that the types file does not list, or ignores, is
read as numbers for this check only. The types file is not changed.

    python -m deepsynth.analysis.score_formula --config <run config> --experiment experiments/<folder> \\
        --formula total=item1,item2,item3 --formula other_total=item4,item5
"""

import argparse
import os
import tempfile

import numpy as np
import pandas as pd
import yaml

from deepsynth.analysis.column_structure import columns_not_read
from deepsynth.config import Config, load_config
from deepsynth.experiment import Experiment
from deepsynth.preprocessing.build_dataset import input_settings, read_input
from deepsynth.preprocessing.data_types_file import IGNORE, read_types_file
from deepsynth.preprocessing.missing_values import (COLUMN_TYPES, MissingCode, MissingValues, blank_missing, codes_for,
                                                    missing_values_from_config)
from deepsynth.preprocessing.text_to_number import read_number_answers

LOG_NAME = "score_formula.log"
TOLERANCE = 1e-6                       # two scores closer than this are equal (rounding of the file)


def fitted_formula(items: pd.DataFrame, score: pd.Series) -> tuple[pd.Series, float]:
    """The weights and the constant that give the score from the items, by least squares.

    Args:
        items (pd.DataFrame): The items of the patients with everything known.
        score (pd.Series): Their stored score.

    Returns:
        tuple[pd.Series, float]: The weight of each item (NaN for an item with one single value, whose weight
            cannot be known), and the constant.
    """
    varying = [c for c in items if items[c].nunique() > 1]
    design = np.column_stack([items[varying].to_numpy(dtype=float), np.ones(len(items))])
    solution = np.linalg.lstsq(design, score.to_numpy(dtype=float), rcond=None)[0]
    return pd.Series(solution[:-1], index=varying).reindex(items.columns), float(solution[-1])


def agreement(score: pd.Series, computed: pd.Series) -> float:
    """The share of the patients whose stored score equals the computed one.

    Args:
        score (pd.Series): The stored scores.
        computed (pd.Series): The computed scores of the same patients.

    Returns:
        float: Between 0 and 1.
    """
    return float(np.mean((score - computed).abs() < TOLERANCE))


def formula_report(score: pd.Series, items: pd.DataFrame) -> str:
    """The text of the log file.

    Args:
        score (pd.Series): The stored score of every patient, as numbers (NaN: missing).
        items (pd.DataFrame): The items of every patient, as numbers (NaN: missing).

    Returns:
        str: Counts, weights and agreement; no value of a patient.
    """
    answered = items.notna().all(axis=1)
    known = answered & score.notna()
    lines = [f"Is {score.name} a formula of {items.shape[1]} items?",
             "Counts and weights only, no value of a patient.", "",
             f"{len(score)} patients",
             f"  score and every item known  {int(known.sum())}",
             f"  score, an item missing      {int((score.notna() & ~answered).sum())}",
             f"  every item, no score        {int((score.isna() & answered).sum())}", ""]
    if known.sum() <= items.shape[1] + 1:
        return "\n".join([*lines, "Too few patients with everything known to find a formula."]) + "\n"
    weights, constant = fitted_formula(items[known], score[known])
    rounded = items[known].mul(weights.round().fillna(0)).sum(axis=1) + round(constant)
    lines += ["Weight of each item (- : one single value, weight unknown)",
              *(f"  {c}  {'-' if pd.isna(w) else f'{w:.3f}'}" for c, w in weights.items()),
              f"  constant  {constant:.3f}", "",
              "Stored score equal to",
              f"  the plain sum of the items       {100 * agreement(score[known], items[known].sum(axis=1)):.2f}%",
              f"  the weights rounded to whole     {100 * agreement(score[known], rounded):.2f}%"]
    return "\n".join(lines) + "\n"


def parse_formula(text: str) -> tuple[str, list[str]]:
    """Read one --formula argument.

    Args:
        text (str): "score=item1,item2,...".

    Returns:
        tuple[str, list[str]]: The score and its items, lower-cased.

    Raises:
        ValueError: If the text has no score or no item.
    """
    score, _, items = text.lower().partition("=")
    names = [name.strip() for name in items.split(",") if name.strip()]
    if not score.strip() or not names:
        raise ValueError(f"--formula {text!r}: expected score=item1,item2,...")
    return score.strip(), names


def untyped_codes(missing_values: MissingValues, column: str) -> tuple[MissingCode, ...]:
    """The missing codes of a column without a type: the codes of every type, and its own.

    Args:
        missing_values (MissingValues): input.missing_values.
        column (str): The column (lower-cased).

    Returns:
        tuple[MissingCode, ...]: The codes, each once.
    """
    return tuple(dict.fromkeys(code for t in COLUMN_TYPES for code in codes_for(missing_values, t, column)))


def number_columns(cfg: Config, columns: list[str]) -> pd.DataFrame:
    """The given input columns as numbers, one row per patient, whether they have a type or not.

    The columns without a type are read through a temporary types file that types them as continue. For them, the
    missing codes of every column type count, since their own type is not known.

    Args:
        cfg (Config): The run config.
        columns (list[str]): The columns to read (lower-cased).

    Returns:
        pd.DataFrame: The numbers (NaN: missing, or a text cell).

    Raises:
        ValueError: If a column is in no input file, or if the types are not in a types file.
    """
    settings = {**input_settings(cfg), "max_missing": None}            # keep a column even if it is nearly empty
    missing_values = missing_values_from_config(cfg.input.missing_values)
    listed = read_types_file(cfg.input.types_file) if cfg.input.types_file else None
    typed = {c for entry in (listed or {}).values() for c, t in (entry or {}).items() if t != IGNORE}
    untyped = [c for c in columns if c not in typed]
    if untyped and listed is None:
        raise ValueError("columns without a type can only be read with a types file (input.types_file)")
    folder = os.path.dirname(cfg.input.csv) if cfg.input.mode == "single" else cfg.input.dir
    not_found = set(untyped)
    for name, entry in (listed or {}).items():
        if entry is not None:
            here = columns_not_read([os.path.join(folder, name)], set())[name]
            found = [c for c in here if c in not_found]
            entry.update(dict.fromkeys(found, "continue"))
            not_found -= set(found)
    if not_found:
        raise ValueError(f"not a column of the input files: {', '.join(sorted(not_found))}")
    if listed is None:
        table, types = read_input(**settings)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            settings["types_file"] = os.path.join(tmp, "types.yaml")
            with open(settings["types_file"], "w", encoding="utf-8") as f:
                yaml.safe_dump({name: IGNORE if entry is None else entry for name, entry in listed.items()}, f)
            table, types = read_input(**settings)
    # Text answers read as numbers as build_dataset reads them (input.text_to_number, input.decimal_comma)
    read_number_answers(table, types.to_dict(), settings["text_to_number"], cfg.input.decimal_comma, missing_values)
    return pd.DataFrame({c: pd.to_numeric(blank_missing(table[c], untyped_codes(missing_values, c) if c in untyped
                                                        else codes_for(missing_values, types[c], c)), errors="coerce")
                         for c in columns})


def score_formula(cfg: Config, experiment: Experiment, formulas: list[tuple[str, list[str]]]) -> None:
    """Check whether score columns of the input are formulas of their item columns, and write the log file.

    Args:
        cfg (Config): The run config (input, preprocessing).
        experiment (Experiment): The experiment folder (the log goes in diagnostics/).
        formulas (list[tuple[str, list[str]]]): Each score with its items.
    """
    numbers = number_columns(cfg, list(dict.fromkeys(c for score, items in formulas for c in [score, *items])))
    os.makedirs(experiment.diagnostics_dir, exist_ok=True)
    path = os.path.join(experiment.diagnostics_dir, LOG_NAME)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(formula_report(numbers[score], numbers[items]) for score, items in formulas))
    print(f"\nFormulas of {len(formulas)} scores written to {path}")


def main() -> None:
    """Read the command line and run the check."""
    parser = argparse.ArgumentParser(description=score_formula.__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="YAML run config")
    parser.add_argument("--experiment", required=True, help="the experiment folder")
    parser.add_argument("--formula", required=True, action="append", metavar="SCORE=ITEM,ITEM",
                        help="a score column and its item columns (repeatable)")
    args = parser.parse_args()
    score_formula(load_config(args.config, []), Experiment(args.experiment), [parse_formula(t) for t in args.formula])


if __name__ == "__main__":
    main()
