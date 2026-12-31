"""Which text answers do the number columns hold? For the owner of the data: the answers are shown.

UNLIKE THE OTHER DIAGNOSTICS, THIS ONE PRINTS CELL VALUES. It is run by the person who is allowed to see the data, in
their own terminal. It writes no file and no log, and coding agents must never run it (rules.md, Rule 1).

A continue or ord column can hold text beside its numbers: a value beyond a limit (">60"), a number with its label
("0 = never"), or an answer that was not given ("unknown"). Only somebody who knows the data can say what each one
means. For every continue and ord column that holds text, the script prints its distinct texts, the most frequent
first, with the number of patients. The numbers themselves are only counted. Numbers written with a decimal comma are
counted on a line of their own.

The cells are first read as build_dataset reads them: a text listed in input.text_to_number is counted with the
numbers, and so are the numbers with a decimal comma when input.decimal_comma is true. What is listed is therefore what
is left to clean (both settings are TEMPORARY: the data should be cleaned upstream).

    python -m deepsynth.analysis.text_answers --config <run config>
    python -m deepsynth.analysis.text_answers --config <run config> --columns a b     only these columns, of any type
"""

import argparse

import pandas as pd

from deepsynth.config import Config, load_config
from deepsynth.preprocessing.build_dataset import input_settings, read_input
from deepsynth.preprocessing.missing_values import MissingCode, codes_for, missing_mask, missing_values_from_config
from deepsynth.preprocessing.text_to_number import read_number_answers, text_to_number_from_config

NUMBER_TYPES = ("continue", "ord")          # the types whose text cells are listed when no column is named
DECIMAL_COMMA = r"[+-]?\d+,\d+"
MAX_TEXTS = 30                              # texts shown per column


def text_answers(values: pd.Series, codes: tuple[MissingCode, ...]) -> tuple[int, int, pd.Series]:
    """Sort the observed cells of a column into numbers, numbers with a decimal comma, and texts.

    Args:
        values (pd.Series): The raw cells of the column.
        codes (tuple[MissingCode, ...]): Its missing codes.

    Returns:
        tuple[int, int, pd.Series]: The count of numbers, the count of numbers with a decimal comma, and the
            patients per distinct text, the most frequent first (ties: in text order).
    """
    present = values[~missing_mask(values, codes)].astype(str).str.strip()
    number = pd.to_numeric(present, errors="coerce").notna()
    comma = ~number & present.str.fullmatch(DECIMAL_COMMA)
    texts = present[~number & ~comma].value_counts().sort_index().sort_values(ascending=False, kind="stable")
    return int(number.sum()), int(comma.sum()), texts


def format_answers(column: str, column_type: str, numbers: int, commas: int, texts: pd.Series) -> str:
    """The lines printed for one column.

    Args:
        column (str): The column name.
        column_type (str): Its declared type.
        numbers (int): See text_answers.
        commas (int): See text_answers.
        texts (pd.Series): See text_answers.

    Returns:
        str: The title line, then one line per kind of cell or text.
    """
    lines = [f"{column} ({column_type})", f"  {numbers:>6}  numbers"]
    if commas:
        lines.append(f"  {commas:>6}  numbers with a decimal comma")
    lines += [f'  {count:>6}  "{text}"' for text, count in texts.head(MAX_TEXTS).items()]
    if len(texts) > MAX_TEXTS:
        lines.append(f"          and {len(texts) - MAX_TEXTS} other texts")
    return "\n".join(lines)


def list_text_answers(cfg: Config, columns: list[str]) -> None:
    """Print the text answers of the number columns in the terminal. Nothing is written to a file.

    Args:
        cfg (Config): The run config (input).
        columns (list[str]): Only these typed columns, of any type (empty: every continue and ord column with text).

    Raises:
        ValueError: If a named column is not a typed column of the input.
    """
    table, types = read_input(**input_settings(cfg))
    unknown = [c for c in columns if c not in types.index]
    if unknown:
        raise ValueError(f"not typed columns of the input: {', '.join(unknown)}")
    missing_values = missing_values_from_config(cfg.input.missing_values)
    read_number_answers(table, types.to_dict(), text_to_number_from_config(cfg.input.text_to_number),
                        cfg.input.decimal_comma, missing_values)
    print("\nText answers (number of patients, answer). Shown here only, no file is written.\n")
    for column in columns or [c for c, t in types.items() if t in NUMBER_TYPES]:
        numbers, commas, texts = text_answers(table[column], codes_for(missing_values, types[column], column))
        if columns or commas or len(texts):
            print(format_answers(column, types[column], numbers, commas, texts), end="\n\n")


def main() -> None:
    """Read the command line and print the answers."""
    parser = argparse.ArgumentParser(description=list_text_answers.__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="YAML run config")
    parser.add_argument("--columns", nargs="+", default=[], help="only these typed columns")
    args = parser.parse_args()
    list_text_answers(load_config(args.config, []), [c.strip().lower() for c in args.columns])


if __name__ == "__main__":
    main()
