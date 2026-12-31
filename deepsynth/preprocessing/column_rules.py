"""deepsynth/preprocessing/column_rules.py

Which columns are trained, and what the output contains (preprocessing.column_rules).

    drop_dominant   the rules of every run made before this setting existed: columns with a missing share above
                    max_missing are dropped table by table when the files are read; cat/ord columns where one
                    value is above max_dominance are dropped (continuous ones too with continuous_dominance:
                    drop). A dropped column is absent from the output.
    keep_dominant   each column is judged once, on the final table (after the visit filter, the join and the
                    conversion of continuous columns to numbers), in this order:

        rule                 the column has                                   trained   in the output
        too_few_observed     a missing share above max_missing, or fewer      no        absent (listed in the report)
                             observed patients than min_observed
        single_value         one single observed value                        no        written back with that value
        trained              anything else, even 99 % one value               yes       generated

A written-back column without missing cells gets its value for every synthetic patient. With missing cells, a
yes/no column "<name>__observed" is trained with the categorical columns: the output has the value where it
says yes and is empty where it says no. That helper column is never in the output and never scored.

"Missing" is input.missing_values (missing_values.py). No value is ever printed: the logs give the column
name, its rule and its number of observed patients.

    judge_columns(df, types, ...)     the decision for every column
    add_observed_helpers(df, ...)     the yes/no helper columns of the written-back columns that have missing cells
    describe_decisions(decisions)     the log lines
"""

from dataclasses import dataclass

import pandas as pd

from deepsynth.preprocessing.missing_values import MissingValues, codes_for, missing_mask

TOO_FEW_OBSERVED = "too_few_observed"
SINGLE_VALUE = "single_value"
TRAINED = "trained"
OBSERVED_SUFFIX = "__observed"                      # name suffix of the helper columns
OBSERVED_YES, OBSERVED_NO = "yes", "no"             # the two values of a helper column

WrittenValue = str | int | float                    # a written-back value, as stored in metadata.json


@dataclass(frozen=True)
class ColumnDecision:
    """What happens to one input column."""
    column: str                     # the column name
    column_type: str                # cat, ord, continue or heure
    rule: str                       # TOO_FEW_OBSERVED, SINGLE_VALUE or TRAINED
    observed: int                   # number of patients with a value
    patients: int                   # number of patients of the final table
    value: WrittenValue | None      # the single value (SINGLE_VALUE only)

    @property
    def has_missing(self) -> bool:
        """Whether some patients have no value."""
        return self.observed < self.patients

    @property
    def helper(self) -> str | None:
        """The name of the yes/no helper column (a written-back column with missing cells), else None."""
        return f"{self.column}{OBSERVED_SUFFIX}" if self.rule == SINGLE_VALUE and self.has_missing else None


def _distinct_values(observed: pd.Series, column_type: str) -> pd.Series:
    """The observed values as the encoders tell them apart.

    continue: numbers. ord: numbers when every value is a number, otherwise text (as encode_ordinal). cat: text
    (as encode_categorical). heure: text without the spaces around it.

    Args:
        observed (pd.Series): The observed cells of one column.
        column_type (str): Its type.

    Returns:
        pd.Series: The values, one per observed patient.
    """
    if column_type == "continue":
        return pd.to_numeric(observed, errors="coerce")
    if column_type == "ord":
        numbers = pd.to_numeric(observed, errors="coerce")
        return numbers if numbers.notna().all() else observed.astype(str)
    if column_type == "heure":
        return observed.astype(str).str.strip()
    return observed.astype(str)


def _as_written(value: object, column_type: str) -> WrittenValue:
    """A single value as it is written back in the output (and stored in metadata.json).

    continue: a float. ord: the text of the level, as the ordinal legend writes it. cat and heure: the text.

    Args:
        value (object): The single observed value.
        column_type (str): Its column type.

    Returns:
        WrittenValue: The value to write back.
    """
    if column_type == "continue":
        return float(value)
    if column_type == "ord":
        return str(value)
    return str(value)


def judge_column(values: pd.Series, column: str, column_type: str, missing_values: MissingValues,
                 max_missing: float, min_observed: int | None) -> ColumnDecision:
    """The rule of one column of the final table (see the module docstring).

    Args:
        values (pd.Series): Its cells (continuous columns already numbers).
        column (str): Its name.
        column_type (str): cat, ord, continue or heure.
        missing_values (MissingValues): input.missing_values.
        max_missing (float): preprocessing.max_missing: above this missing share, too few observed.
        min_observed (int | None): preprocessing.min_observed: fewer observed patients is too few (None: no minimum).

    Returns:
        ColumnDecision: The decision.
    """
    observed_mask = ~missing_mask(values, codes_for(missing_values, column_type, column))
    observed = int(observed_mask.sum())
    patients = len(values)
    missing_share = 1.0 - observed / patients if patients else 1.0
    if observed == 0 or missing_share > max_missing or (min_observed is not None and observed < min_observed):
        return ColumnDecision(column, column_type, TOO_FEW_OBSERVED, observed, patients, None)
    distinct = _distinct_values(values[observed_mask], column_type).dropna().unique()
    if len(distinct) == 1:
        return ColumnDecision(column, column_type, SINGLE_VALUE, observed, patients,
                              _as_written(distinct[0], column_type))
    return ColumnDecision(column, column_type, TRAINED, observed, patients, None)


def judge_columns(df: pd.DataFrame, types: dict[str, str], missing_values: MissingValues, max_missing: float,
                  min_observed: int | None) -> list[ColumnDecision]:
    """The rule of every typed column of the final table, in the order of `types`.

    Args:
        df (pd.DataFrame): The final table (continuous columns already numbers).
        types (dict[str, str]): column -> cat, ord, continue or heure.
        missing_values (MissingValues): input.missing_values.
        max_missing (float): preprocessing.max_missing.
        min_observed (int | None): preprocessing.min_observed.

    Returns:
        list[ColumnDecision]: One decision per column.

    Raises:
        ValueError: If an input column name already ends with the helper suffix.
    """
    clashing = [c for c in types if c.endswith(OBSERVED_SUFFIX)]
    if clashing:
        raise ValueError(f"column names ending with '{OBSERVED_SUFFIX}' are reserved for the helper columns of "
                         f"preprocessing.column_rules: keep_dominant; rename: {clashing}")
    return [judge_column(df[c], c, t, missing_values, max_missing, min_observed) for c, t in types.items()]


def add_observed_helpers(df: pd.DataFrame, decisions: list[ColumnDecision],
                         missing_values: MissingValues) -> list[str]:
    """Add the yes/no helper column of every written-back column that has missing cells, in place.

    Args:
        df (pd.DataFrame): The final table; one column "<name>__observed" is added per such column.
        decisions (list[ColumnDecision]): The decisions (see judge_columns).
        missing_values (MissingValues): input.missing_values.

    Returns:
        list[str]: The names of the helper columns added (cat columns, trained with the others).
    """
    helpers = []
    for d in decisions:
        if d.helper is None:
            continue
        observed = ~missing_mask(df[d.column], codes_for(missing_values, d.column_type, d.column))
        df[d.helper] = observed.map({True: OBSERVED_YES, False: OBSERVED_NO})
        helpers.append(d.helper)
    return helpers


def check_conditioning(decisions: list[ColumnDecision], conditioning: list[str]) -> None:
    """A conditioning column must be trained.

    Args:
        decisions (list[ColumnDecision]): The decisions.
        conditioning (list[str]): conditioning.columns.

    Raises:
        ValueError: If a conditioning column has too few observed values or a single value.
    """
    bad = [d for d in decisions if d.column in conditioning and d.rule != TRAINED]
    if bad:
        raise ValueError("conditioning.columns: these columns are not trained, so they cannot condition the "
                         "diffusion model: " + ", ".join(f"{d.column} ({d.rule}, {d.observed} observed)"
                                                         for d in bad))


def describe_decisions(decisions: list[ColumnDecision]) -> str:
    """The log: one line per column that is not trained (name, rule, observed patients), never a value.

    Args:
        decisions (list[ColumnDecision]): The decisions.

    Returns:
        str: The lines.
    """
    lines = [f"Column rules (keep_dominant): {sum(d.rule == TRAINED for d in decisions)} trained, "
             f"{sum(d.rule == SINGLE_VALUE for d in decisions)} written back (single value), "
             f"{sum(d.rule == TOO_FEW_OBSERVED for d in decisions)} left out (too few observed)"]
    for d in decisions:
        if d.rule == TRAINED:
            continue
        note = f", helper {d.helper}" if d.helper else ""
        lines.append(f"  {d.column} ({d.column_type}): {d.rule}, {d.observed} of {d.patients} observed{note}")
    return "\n".join(lines)


def not_learned_record(decisions: list[ColumnDecision]) -> list[dict[str, str | int]]:
    """The columns not trained, for metadata.json and the report (no value).

    Args:
        decisions (list[ColumnDecision]): The decisions.

    Returns:
        list[dict[str, str | int]]: One entry per column: column, type, rule, observed, patients.
    """
    return [{"column": d.column, "type": d.column_type, "rule": d.rule, "observed": d.observed,
             "patients": d.patients} for d in decisions if d.rule != TRAINED]


def written_back_record(decisions: list[ColumnDecision]) -> dict[str, dict[str, WrittenValue | str | None]]:
    """The written-back columns, for metadata.json: what decode_dataset needs to write them back.

    Args:
        decisions (list[ColumnDecision]): The decisions.

    Returns:
        dict[str, dict[str, WrittenValue | str | None]]: column -> {type, value, helper (None: no missing cell)}.
    """
    return {d.column: {"type": d.column_type, "value": d.value, "helper": d.helper}
            for d in decisions if d.rule == SINGLE_VALUE}
