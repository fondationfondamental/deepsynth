"""deepsynth/config.py

Load, override and validate the YAML run config, and give every value its Python type.

There are no defaults: every key must be present in the file, so a config is a
complete record of a run. Unknown keys are errors (typo protection). All the
problems are reported together, each one naming the exact key.

This module only checks the *structure and values* of the config. Checks that
look at the input files themselves (type row present, ...) are in
deepsynth/preprocessing/check_input.py.

    load_config(path, overrides)   the validated config, every value with its Python type
    save_config(cfg, experiment, argv)   the config used, written into the experiment folder
"""

import copy
import datetime
import math
import os
import platform
import re
import shlex
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import yaml

from deepsynth.utils.search_grid import SEARCH_KEYS
from deepsynth.utils.score_config import DECODED_VALUES, SCORE_KEYS
from deepsynth.utils.training_config import (BETA_ERROR_SIGNS, MISSING_HEAD_INPUTS, ORDINAL_EXPECTED_LEVELS,
                                             RECONSTRUCTION_AVERAGES, TRAINING_KEYS)

# preprocessing.normal_score: how continuous columns are mapped to N(0, 1) (deepsynth/preprocessing/normal_score.py)
NORMAL_SCORES = ("sklearn_quantile", "mid_rank", "auto")
# preprocessing.continuous_dominance: what to do with a continuous column where one value dominates
CONTINUOUS_DOMINANCE = ("keep", "drop")
# preprocessing.column_rules: which columns are trained and what the output contains (preprocessing/column_rules.py)
COLUMN_RULES = ("drop_dominant", "keep_dominant")
# input.missing_values: the column types that get missing codes (deepsynth/preprocessing/missing_values.py)
MISSING_VALUE_TYPES = ("cat", "ord", "continue", "heure")
# input.missing_values.columns: the codes of single columns, added to the codes of their type
MISSING_VALUE_COLUMNS = "columns"
# Shown when a config written before input.missing_values.columns existed is loaded
MISSING_VALUE_COLUMNS_ABSENT = (
    "input.missing_values.columns: missing.\n"
    "      This setting gives missing codes to single columns, added to the codes of their type.\n"
    "      To keep this config working exactly as before, add this line under input.missing_values:\n"
    "          columns: {}\n"
    "      To give codes to single columns:\n"
    "          columns: {<column>: 9999, <other column>: [0, 9]}")
# input.unread_text: what to do with a text cell left in a continue or ord column (preprocessing/text_to_number.py)
UNREAD_TEXT = ("legacy", "stop")


def _absent_input_key(key: str, meaning: str, line: str) -> str:
    """The message shown when a config written before an input key existed is loaded.

    Args:
        key (str): The key, under input (e.g. "decimal_comma").
        meaning (str): What the key does, one sentence.
        line (str): The line that keeps the config's behaviour exactly as before (e.g. "decimal_comma: false").

    Returns:
        str: The problem, on several lines.
    """
    return (f"input.{key}: missing.\n"
            f"      {meaning}\n"
            "      To keep this config working exactly as before, add this line under input:\n"
            f"          {line}")


TEXT_TO_NUMBER_ABSENT = _absent_input_key(
    "text_to_number", "TEMPORARY setting (clean the data upstream instead): the number each text answer of a continue "
    "or ord column is worth, e.g. {<column>: {\">60\": 61}}.", "text_to_number: {}")
DECIMAL_COMMA_ABSENT = _absent_input_key(
    "decimal_comma", "TEMPORARY setting (clean the data upstream instead): true reads \"0,85\" in a continue or ord "
    "column as 0.85.", "decimal_comma: false")
UNREAD_TEXT_ABSENT = _absent_input_key(
    "unread_text", "What to do with a text cell that is still not a number in a continue or ord column: legacy (as "
    "before) or stop (build_dataset stops and names the columns).", "unread_text: legacy")

# Shown when a config written before decoding.derived_columns existed is loaded
DERIVED_COLUMNS_ABSENT = (
    "decoding.derived_columns: missing.\n"
    "      TEMPORARY setting: totals computed after the generation from their decoded items (constant + sum of\n"
    "      weight x item); a total is not trained.\n"
    "      To keep this config working exactly as before, add this line under decoding:\n"
    "          derived_columns: {}\n"
    "      To compute a total:\n"
    "          derived_columns: {<total>: {constant: 0, items: {<item 1>: 1, <item 2>: {weight: 1, values: "
    "{\"yes\": 1, \"no\": 0}}}}}")

# Shown when a config written before vae.continuous_training.missing_head_input existed is loaded
MISSING_HEAD_INPUT_ABSENT = (
    "vae.continuous_training.missing_head_input: missing.\n"
    "      What the part of the continuous VAE that predicts the missing cells reads: latent_and_pattern (the\n"
    "      latent and the real pattern of missing cells, as before) or latent (the latent only; the missing cells are\n"
    "      then drawn first, and the values decoded with them).\n"
    "      To keep this config working exactly as before, add this line under vae.continuous_training:\n"
    "          missing_head_input: latent_and_pattern")

# Shown when a config written before vae.continuous_training.min_component_std existed is loaded
MIN_COMPONENT_STD_ABSENT = (
    "vae.continuous_training.min_component_std: missing.\n"
    "      The smallest width of each bell curve the continuous VAE mixes to give a value, in normal scores\n"
    "      (0 = no minimum, as before). Without a minimum, the model can copy a few columns very precisely and\n"
    "      neglect the others.\n"
    "      To keep this config working exactly as before, add this line under vae.continuous_training:\n"
    "          min_component_std: 0")

# Shown when a config written before vae.continuous_training.reconstruction_average existed is loaded
RECONSTRUCTION_AVERAGE_ABSENT = (
    "vae.continuous_training.reconstruction_average: missing.\n"
    "      How the continuous VAE averages its reconstruction error: cells (over all observed cells, so a column\n"
    "      with few observed cells weighs little; as before) or columns (each column over its own observed cells,\n"
    "      then the columns: every column weighs the same).\n"
    "      To keep this config working exactly as before, add this line under vae.continuous_training:\n"
    "          reconstruction_average: cells")

# Shown when a config written before vae.categorical_training.ordinal_expected_level existed is loaded
ORDINAL_EXPECTED_LEVEL_ABSENT = (
    "vae.categorical_training.ordinal_expected_level: missing.\n"
    "      The number given to an ordinal column where columns are compared through correlations (the categorical\n"
    "      VAE's correlation loss and the fusion): sigmoid_sum (as before; it does not follow the level: a patient\n"
    "      sure of level 0 and one sure of level 3 get the same number) or softmax (the expected level).\n"
    "      To keep this config working exactly as before, add this line under vae.categorical_training:\n"
    "          ordinal_expected_level: sigmoid_sum")

NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")    # run name (used in a folder name)
IDENT_RE = re.compile(r"^[A-Za-z0-9_]+$")    # column-name prefixes, column names, phase names
LOWER_IDENT_RE = re.compile(r"^[a-z0-9_]+$")  # names given to columns (the input column names are read in lower case)

# Rules of the settings of a VAE grid search, for the candidate lists (vae.<kind>_search)
# and for the fallback values used when a phase is skipped (vae.<kind>_fallback). Which
# settings each VAE has is in deepsynth/utils/search_grid.py (SEARCH_KEYS).
#   key -> (integers only?, minimum, minimum excluded?)
SEARCH_SETTINGS = {
    "z_dim": (True, 1, False),
    "target_kld": (False, 0, True),
    "beta_max": (False, 0, True),
    "Kp": (False, 0, False),
    "Ki": (False, 0, False),
    "corr_ssim_weight": (False, 0, False),
    "emb_dim": (True, 1, False),
    "batch_size": (True, 1, False),
    "epochs": (True, 1, False),
    "hidden_dim": (True, 1, False),
}

# Rules of the fixed training settings of a VAE (vae.<kind>_training). Which settings each
# VAE has is in deepsynth/utils/training_config.py (TRAINING_KEYS).
#   key -> (integers only?, minimum, minimum excluded?, maximum)
TRAINING_SETTINGS = {
    "learning_rate": (False, 0, True, None),
    "weight_decay": (False, 0, False, None),
    "grad_clip": (False, 0, True, None),
    "val_ratio": (False, 0, True, 0.99),
    "patience": (True, 1, False, None),
    "beta_init": (False, 0, False, None),
    "beta_min": (False, 0, False, None),
    "beta_valid_min": (False, 0, False, None),
    "mask_weight": (False, 0, False, None),
    "ssim_mask_threshold": (False, 0, False, 1),
    "ssim_alpha": (False, 0, False, 1),
    "ssim_min_batch": (True, 2, False, None),
    "search_runs": (True, 1, False, None),
    "final_runs": (True, 1, False, None),
    "first_seed": (True, 0, False, None),
    "gmm_components": (True, 1, False, None),
    "mean_anchor_weight": (False, 0, False, None),
    "gumbel_tau": (False, 0, True, None),
    "quantile_loss_weight": (False, 0, False, None),   # 0 = off
    "quantile_tail_share": (False, 0, True, 0.5),      # share of the ranks counted as tails (both sides)
    "quantile_tail_boost": (False, 1, False, None),    # 1 = no extra weight on the tails
}

# Rules of the settings of the VAE score (vae.<kind>_score). Which settings there are is in
# deepsynth/utils/score_config.py (SCORE_KEYS). Weights are >= 0; the beta of the ELBO is > 0.
#   key -> (minimum, minimum excluded?)
SCORE_SETTINGS = {
    "marginal_distance_weight": (0, False),
    "association_weight": (0, False),
    "val_loss_weight": (0, False),
    "kld_gap_weight": (0, False),
    "dead_dims_weight": (0, False),
    "latent_variance_weight": (0, False),
    "latent_independence_weight": (0, False),
    "dead_dim_threshold": (0, False),
    "elbo_beta": (0, True),
}

# The validated config: nested attributes, e.g. cfg.fusion.epochs. cfg.raw is the same data as a dict.
Config = SimpleNamespace

# Noise schedules the diffusion code knows (tab_ddpm/gaussian_multinomial_diffsuion.py).
DIFFUSION_SCHEDULERS = ("linear", "cosine")

_MISSING = object()   # marks a required value that is absent (None can be a legal value)


def _is_layer_list(value: object) -> bool:
    """Whether a value is the layer widths of one denoiser: a non-empty list of integers >= 1 (not booleans).

    Args:
        value (object): The value read from the config.

    Returns:
        bool: True for e.g. [1024, 1024, 1024].
    """
    return (isinstance(value, list) and len(value) > 0
            and all(isinstance(w, int) and not isinstance(w, bool) and w >= 1 for w in value))


class ConfigError(Exception):
    """Raised with the full list of problems found in the config."""

    def __init__(self, problems: list[str]) -> None:
        """Keep every problem found.

        Args:
            problems (list[str]): One line per problem, each naming the exact key.
        """
        super().__init__("\n".join(problems))
        self.problems = problems


class _Validator:
    """Reads values out of the raw dict, records problems and tracks the keys used."""

    def __init__(self, raw: dict) -> None:
        """Start validating a config.

        Args:
            raw (dict): The config as loaded from the YAML file (after --set overrides).
        """
        self.raw = raw                  # the config as loaded from the YAML file
        self.problems: list[str] = []   # every problem found, reported together at the end
        self.used: set[str] = set()     # keys that were read: the others are unknown keys
        self.floats: set[str] = set()   # keys read with number(): given to the code as float (see _typed)

    # -- access ------------------------------------------------------------

    def peek(self, path: str) -> tuple[object, bool]:
        """Return (value, found) for a dotted path and mark the key as used.

        Args:
            path (str): Dotted path of the key, e.g. "fusion.epochs".

        Returns:
            tuple[object, bool]: The value (None if absent) and whether the key exists.
        """
        self.used.add(path)
        node = self.raw
        for part in path.split("."):
            if not isinstance(node, dict) or part not in node:
                return None, False
            node = node[part]
        return node, True

    def _value(self, path: str) -> object:
        """The value at path, or _MISSING (and a problem recorded) if absent or empty.

        Args:
            path (str): Dotted path of the key, e.g. "fusion.epochs".

        Returns:
            object: The value, or _MISSING.
        """
        val, found = self.peek(path)
        if not found or val is None or val == "" or val == []:
            self.problems.append(f"{path}: required (missing or empty)")
            return _MISSING
        return val

    def ignore(self, path: str) -> None:
        """Mark a key (and everything below it) as used without validating it.

        Args:
            path (str): Dotted path of the key, e.g. "fusion.epochs".
        """
        val, found = self.peek(path)
        if found and isinstance(val, dict):
            for key in val:
                self.ignore(f"{path}.{key}")

    # -- typed getters: return the raw value, or None after recording a problem

    def text(self, path: str, pattern: re.Pattern | None = None, hint: str = "") -> str | None:
        """A text value, optionally matching a pattern.

        Args:
            path (str): Dotted path of the key, e.g. "fusion.epochs".
            pattern (re.Pattern | None): Pattern the text must match (None: any text).
            hint (str): What the pattern allows, shown in the problem message.

        Returns:
            str | None: The text, or None after recording a problem.
        """
        val = self._value(path)
        if val is _MISSING:
            return None
        if not isinstance(val, str) or (pattern and not pattern.match(val)):
            self.problems.append(f"{path}: expected text{' (' + hint + ')' if hint else ''}, got {val!r}")
            return None
        return val

    def choice(self, path: str, options: tuple) -> object | None:
        """A value that must be one of `options`.

        Args:
            path (str): Dotted path of the key, e.g. "fusion.epochs".
            options (tuple): The allowed values.

        Returns:
            object | None: The value, or None after recording a problem.
        """
        val = self._value(path)
        if val is _MISSING:
            return None
        if val not in options:
            self.problems.append(f"{path}: must be one of {list(options)}, got {val!r}")
            return None
        return val

    def integer(self, path: str, minimum: int | None = None) -> int | None:
        """An integer (booleans do not count), at least `minimum`.

        Args:
            path (str): Dotted path of the key, e.g. "fusion.epochs".
            minimum (int | None): Smallest allowed value (None: no minimum).

        Returns:
            int | None: The value, or None after recording a problem.
        """
        val = self._value(path)
        if val is _MISSING:
            return None
        if isinstance(val, bool) or not isinstance(val, int) or (minimum is not None and val < minimum):
            self.problems.append(f"{path}: expected an integer{f' >= {minimum}' if minimum is not None else ''}, got {val!r}")
            return None
        return val

    def number(self, path: str, minimum: float | None = None, maximum: float | None = None,
               min_open: bool = False) -> float | str | None:
        """A number. PyYAML reads '3e-4' (no dot) as text: numeric text is accepted.

        The key is recorded in self.floats, so that the steps receive it as a float (see _typed).

        Args:
            path (str): Dotted path of the key, e.g. "fusion.epochs".
            minimum (float | None): Lower bound (None: none).
            maximum (float | None): Upper bound, included (None: none).
            min_open (bool): Whether the lower bound itself is excluded.

        Returns:
            float | str | None: The raw value (a number or numeric text), or None after recording a problem.
        """
        self.floats.add(path)
        val = self._value(path)
        if val is _MISSING:
            return None
        try:
            x = float(val) if not isinstance(val, bool) else None
        except (TypeError, ValueError):
            x = None
        too_low = x is not None and minimum is not None and (x <= minimum if min_open else x < minimum)
        too_high = x is not None and maximum is not None and x > maximum
        if x is None or too_low or too_high:
            bounds = []
            if minimum is not None:
                bounds.append(f"{'>' if min_open else '>='} {minimum}")
            if maximum is not None:
                bounds.append(f"<= {maximum}")
            wanted = "a number" + (" " + " and ".join(bounds) if bounds else "")
            self.problems.append(f"{path}: expected {wanted}, got {val!r}")
            return None
        return val

    def number_or_null(self, path: str, minimum: float | None = None, min_open: bool = False) -> float | str | None:
        """A number, or null (written out: the key must be present).

        null stays None for the steps (it is not recorded in self.floats); a number is checked by number().

        Args:
            path (str): Dotted path of the key, e.g. "decoding.cont_std_max".
            minimum (float | None): Lower bound of the number (None: none).
            min_open (bool): Whether the lower bound itself is excluded.

        Returns:
            float | str | None: The raw value, or None (null, or after recording a problem).
        """
        val, found = self.peek(path)
        if found and val is None:
            return None
        if not found:
            self.problems.append(f"{path}: required (a number, or null)")
            return None
        return self.number(path, minimum=minimum, min_open=min_open)

    def boolean(self, path: str) -> bool | None:
        """true or false.

        Args:
            path (str): Dotted path of the key, e.g. "fusion.epochs".

        Returns:
            bool | None: The value, or None after recording a problem.
        """
        val = self._value(path)
        if val is _MISSING:
            return None
        if not isinstance(val, bool):
            self.problems.append(f"{path}: expected true or false, got {val!r}")
            return None
        return val

    def names(self, path: str, hint: str) -> list[str] | None:
        """A non-empty list of identifiers.

        Args:
            path (str): Dotted path of the key, e.g. "fusion.epochs".
            hint (str): What the names are, shown in the problem message.

        Returns:
            list[str] | None: The names, or None after recording a problem.
        """
        val = self._value(path)
        if val is _MISSING:
            return None
        if not (isinstance(val, list) and all(isinstance(x, str) and IDENT_RE.match(x) for x in val)):
            self.problems.append(f"{path}: expected a list of names ({hint}), got {val!r}")
            return None
        return val

    def numbers(self, path: str, integer: bool = False, minimum: float | None = None,
                min_open: bool = False) -> list[float] | None:
        """A non-empty list of numbers (the candidate values of a search).

        The cleaned list (numeric text such as '1e-3' turned into a number)
        replaces the raw one, so everything downstream sees real numbers.

        Args:
            path (str): Dotted path of the key, e.g. "fusion.epochs".
            integer (bool): Whether only integers are allowed.
            minimum (float | None): Lower bound of every value (None: none).
            min_open (bool): Whether the lower bound itself is excluded.

        Returns:
            list[float] | None: The cleaned list, or None after recording a problem.
        """
        val = self._value(path)
        if val is _MISSING:
            return None
        cleaned = []
        ok = isinstance(val, list)
        for item in val if ok else []:
            x = None
            if not isinstance(item, bool):
                if integer:
                    x = item if isinstance(item, int) else None
                else:
                    try:
                        x = float(item)
                    except (TypeError, ValueError):
                        x = None
            too_low = x is not None and minimum is not None and (x <= minimum if min_open else x < minimum)
            if x is None or too_low:
                ok = False
                break
            cleaned.append(x)
        if not ok:
            bound = f" {'>' if min_open else '>='} {minimum}" if minimum is not None else ""
            self.problems.append(f"{path}: expected a list of {'integers' if integer else 'numbers'}{bound}, got {val!r}")
            return None
        node = self.raw
        *parents, last = path.split(".")
        for part in parents:
            node = node[part]
        node[last] = cleaned
        return cleaned

    def choices(self, path: str, options: tuple) -> list | None:
        """A non-empty list whose items are each one of `options`.

        Args:
            path (str): Dotted path of the key, e.g. "fusion.epochs".
            options (tuple): The allowed values.

        Returns:
            list | None: The list, or None after recording a problem.
        """
        val = self._value(path)
        if val is _MISSING:
            return None
        if not (isinstance(val, list) and all(x in options for x in val)):
            self.problems.append(f"{path}: expected a list of values from {list(options)}, got {val!r}")
            return None
        return val

    def scalar(self, path: str) -> object | None:
        """A single value (not a list or a section).

        Args:
            path (str): Dotted path of the key, e.g. "fusion.epochs".

        Returns:
            object | None: The value, or None after recording a problem.
        """
        val = self._value(path)
        if val is _MISSING:
            return None
        if isinstance(val, (bool, list, dict)):
            self.problems.append(f"{path}: expected a single value, got {val!r}")
            return None
        return val


def _is_missing_code(code: object) -> bool:
    """Whether a value can be a missing code: a number, or non-empty text (not true/false, not a list).

    Args:
        code (object): One value of input.missing_values.

    Returns:
        bool: True if it is a valid code.
    """
    if isinstance(code, bool):
        return False
    return isinstance(code, (int, float)) or (isinstance(code, str) and bool(code.strip()))


def _codes_are_valid(codes: object) -> bool:
    """Whether a value of input.missing_values is one code or a list of codes ([] included).

    Args:
        codes (object): The value written for one column type or one column.

    Returns:
        bool: True if every code is valid (see _is_missing_code).
    """
    return all(_is_missing_code(c) for c in (codes if isinstance(codes, list) else [codes]))


def _validate_column_codes(v: _Validator, path: str) -> None:
    """input.missing_values.columns: column name -> one code or a list of codes ({}: no column has its own).

    The names must be written as the input names are read: lower case, without spaces around. Whether each name is a
    typed column of the input is checked when the input is read (preprocessing/missing_values.py, check_column_codes).

    Args:
        v (_Validator): The validator holding the raw config; it collects the problems.
        path (str): "input.missing_values.columns".
    """
    columns, found = v.peek(path)
    if not found:
        v.problems.append(MISSING_VALUE_COLUMNS_ABSENT)
        return
    if not isinstance(columns, dict):
        v.problems.append(f"{path}: expected column names with their codes, e.g. {{<column>: 9999}}, or {{}} for "
                          f"none, got {columns!r}")
        return
    for name, codes in columns.items():
        v.used.add(f"{path}.{name}")
        problem = _column_name_problem(path, name)
        if problem:
            v.problems.append(problem)
        if not _codes_are_valid(codes):
            v.problems.append(f"{path}.{name}: expected a number or a text, or a list of them, got {codes!r}")


def _validate_missing_values(v: _Validator) -> None:
    """input.missing_values: for each column type, one code or a list of codes ([]: none), and the codes of single
    columns (columns).

    Every type and columns must be written out (a config is a complete record of a run); an unknown type is refused.

    Args:
        v (_Validator): The validator holding the raw config; it collects the problems.
    """
    path = "input.missing_values"
    example = "e.g. {cat: -1, ord: -1, continue: [], heure: []}"
    section, found = v.peek(path)
    if not isinstance(section, dict):
        v.problems.append(f"{path}: required: the codes that mean 'not collected' in the input files, for each "
                          f"column type ({example}; [] = only empty cells are missing), got {section!r}")
        return
    for column_type in section:
        if column_type not in MISSING_VALUE_TYPES and column_type != MISSING_VALUE_COLUMNS:
            v.used.add(f"{path}.{column_type}")
            v.problems.append(f"{path}.{column_type}: unknown column type: expected one of "
                              f"{list(MISSING_VALUE_TYPES)}")
    for column_type in MISSING_VALUE_TYPES:
        key = f"{path}.{column_type}"
        codes, found = v.peek(key)
        if not found:
            v.problems.append(f"{key}: required: one code, a list of codes, or [] for none")
        elif not _codes_are_valid(codes):
            v.problems.append(f"{key}: expected a number or a text, or a list of them ([] for none), got {codes!r}")
    _validate_column_codes(v, f"{path}.{MISSING_VALUE_COLUMNS}")


def _column_name_problem(path: str, name: object) -> str | None:
    """Why a column name written in the config cannot match an input column, or None if it can.

    The names of the input files are read in lower case, without spaces around.

    Args:
        path (str): The dotted path of the block holding the name.
        name (object): The name, as read from the YAML file.

    Returns:
        str | None: The problem, or None.
    """
    if not isinstance(name, str) or not name.strip():
        return f"{path}: the column name {name!r} must be text: write it in quotes, e.g. \"{name}\""
    if name != name.strip().lower():
        return (f"{path}.{name}: write the column name in lower case without spaces around "
                f"({name.strip().lower()!r}), as the names of the input files are read")
    return None


def _is_text_answer(text: object) -> bool:
    """Whether a key of input.text_to_number can be a text answer: non-empty text that is not a number.

    Args:
        text (object): The key, as read from the YAML file.

    Returns:
        bool: True if it is valid.
    """
    if not isinstance(text, str) or not text.strip():
        return False
    try:
        float(text)
    except ValueError:
        return True
    return False


def _is_finite_number(value: object) -> bool:
    """Whether a value is a finite number (not true/false, not .nan or .inf).

    Args:
        value (object): The value, as read from the YAML file.

    Returns:
        bool: True if it is.
    """
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _validate_text_answers(v: _Validator, path: str, column: str, texts: object) -> None:
    """One column of input.text_to_number: text -> number, two texts never with the same number.

    Args:
        v (_Validator): The validator holding the raw config; it collects the problems.
        path (str): "input.text_to_number".
        column (str): The column name.
        texts (object): Its texts and numbers, as read from the YAML file.
    """
    key = f"{path}.{column}"
    if not isinstance(texts, dict) or not texts:
        v.used.add(key)
        v.problems.append(f"{key}: expected the texts of the column with their numbers, e.g. {{\">60\": 61}}, "
                          f"got {texts!r}")
        return
    seen_texts, seen_numbers = {}, {}
    for text, number in texts.items():
        v.used.add(f"{key}.{text}")
        if not _is_text_answer(text):
            v.problems.append(f"{key}: {text!r} is not a text answer: expected non-empty text that is not already a "
                              "number")
            continue
        if not _is_finite_number(number):
            v.problems.append(f"{key}.{text}: expected a number, got {number!r}")
            continue
        stripped = text.strip()
        if stripped in seen_texts:
            v.problems.append(f"{key}: {seen_texts[stripped]!r} and {text!r} are the same text (spaces around are "
                              "removed)")
        seen_texts[stripped] = text
        if float(number) in seen_numbers:
            v.problems.append(f"{key}: {seen_numbers[float(number)]!r} and {text!r} have the same number {number}: "
                              "two texts of one column cannot have the same number")
        seen_numbers[float(number)] = text


def _validate_text_cells(v: _Validator) -> None:
    """input.text_to_number, input.decimal_comma and input.unread_text (preprocessing/text_to_number.py).

    text_to_number and decimal_comma are TEMPORARY: the data should be cleaned upstream.

    Args:
        v (_Validator): The validator holding the raw config; it collects the problems.
    """
    path = "input.text_to_number"
    columns, found = v.peek(path)
    if not found:
        v.problems.append(TEXT_TO_NUMBER_ABSENT)
    elif not isinstance(columns, dict):
        v.problems.append(f"{path}: expected column names with their texts and numbers, e.g. "
                          f"{{<column>: {{\">60\": 61}}}}, or {{}} for none, got {columns!r}")
    else:
        for column, texts in columns.items():
            problem = _column_name_problem(path, column)
            if problem:
                v.used.add(f"{path}.{column}")
                v.ignore(f"{path}.{column}")
                v.problems.append(problem)
            else:
                _validate_text_answers(v, path, column, texts)
    for key, absent in (("decimal_comma", DECIMAL_COMMA_ABSENT), ("unread_text", UNREAD_TEXT_ABSENT)):
        _, found = v.peek(f"input.{key}")
        if not found:
            v.problems.append(absent)
        elif key == "decimal_comma":
            v.boolean(f"input.{key}")
        else:
            v.choice(f"input.{key}", UNREAD_TEXT)


def _use_all(v: _Validator, path: str, node: object) -> None:
    """Mark a key and every key below it as used (a column name may hold a point, so peek cannot walk it).

    Args:
        v (_Validator): The validator holding the raw config.
        path (str): The dotted path of node.
        node (object): The value at path.
    """
    v.used.add(path)
    if isinstance(node, dict):
        for key, value in node.items():
            _use_all(v, f"{path}.{key}", value)


def _validate_item_values(v: _Validator, key: str, values: object) -> None:
    """The values of a text item of decoding.derived_columns: text answer -> the number it is worth.

    Args:
        v (_Validator): The validator holding the raw config; it collects the problems.
        key (str): The dotted path of the values.
        values (object): As read from the YAML file.
    """
    v.used.add(key)
    if not isinstance(values, dict) or not values:
        v.problems.append(f"{key}: expected the text answers of the item with their numbers, e.g. "
                          f"{{\"yes\": 1, \"no\": 0}}, got {values!r}")
        return
    seen: dict[str, str] = {}
    for text, number in values.items():
        v.used.add(f"{key}.{text}")
        if not _is_text_answer(text):
            v.problems.append(f"{key}: {text!r} is not a text answer: expected non-empty text that is not already a "
                              "number (a number is read as itself)")
        elif not _is_finite_number(number):
            v.problems.append(f"{key}.{text}: expected a number, got {number!r}")
        elif text.strip() in seen:
            v.problems.append(f"{key}: {seen[text.strip()]!r} and {text!r} are the same text (spaces around are "
                              "removed)")
        else:
            seen[text.strip()] = text


def _validate_item(v: _Validator, key: str, spec: object) -> None:
    """One item of a total: a weight, or {weight: <number>, values: {<text>: <number>}} for a text item.

    Args:
        v (_Validator): The validator holding the raw config; it collects the problems.
        key (str): The dotted path of the item.
        spec (object): As read from the YAML file.
    """
    v.used.add(key)
    if _is_finite_number(spec):
        return
    if not isinstance(spec, dict):
        v.problems.append(f"{key}: expected a weight (a number), or {{weight: <number>, values: {{<text>: "
                          f"<number>}}}} for a text item, got {spec!r}")
        return
    v.used.add(f"{key}.weight")
    if not _is_finite_number(spec.get("weight")):
        v.problems.append(f"{key}.weight: expected a number, got {spec.get('weight')!r}")
    if "values" not in spec:
        v.problems.append(f"{key}.values: required with weight (for a number item, write its weight alone)")
    else:
        _validate_item_values(v, f"{key}.values", spec["values"])


def _validate_total_formula(v: _Validator, key: str, formula: object) -> None:
    """One total of decoding.derived_columns: {constant: <number>, items: {<item>: <weight or text item>}}.

    Args:
        v (_Validator): The validator holding the raw config; it collects the problems.
        key (str): The dotted path of the total.
        formula (object): As read from the YAML file.
    """
    v.used.add(key)
    if not isinstance(formula, dict):
        v.problems.append(f"{key}: expected {{constant: <number>, items: {{<item>: <weight>, ...}}}}, got {formula!r}")
        return
    v.used.add(f"{key}.constant")
    if not _is_finite_number(formula.get("constant")):
        v.problems.append(f"{key}.constant: expected a number (0 for a plain weighted sum), got "
                          f"{formula.get('constant')!r}")
    items = formula.get("items")
    v.used.add(f"{key}.items")
    if not isinstance(items, dict) or not items:
        v.problems.append(f"{key}.items: expected the items with their weights, e.g. {{<item 1>: 1, <item 2>: 1}}, "
                          f"got {items!r}")
        return
    for item, spec in items.items():
        problem = _column_name_problem(f"{key}.items", item)
        if problem:
            _use_all(v, f"{key}.items.{item}", spec)
            v.problems.append(problem)
        else:
            _validate_item(v, f"{key}.items.{item}", spec)


def _validate_derived_columns(v: _Validator) -> None:
    """decoding.derived_columns (TEMPORARY, preprocessing/derived_columns.py): totals computed after the generation.

    Also refused: a total among its own items, a total that is an item of another total, a total that is a
    conditioning column (a total is not trained).

    Args:
        v (_Validator): The validator holding the raw config; it collects the problems.
    """
    path = "decoding.derived_columns"
    totals, found = v.peek(path)
    if not found:
        v.problems.append(DERIVED_COLUMNS_ABSENT)
        return
    if not isinstance(totals, dict):
        v.problems.append(f"{path}: expected the totals with their formulas, e.g. {{<total>: {{constant: 0, items: "
                          f"{{<item 1>: 1, <item 2>: 1}}}}}}, or {{}} for none, got {totals!r}")
        return
    for total, formula in totals.items():
        problem = _column_name_problem(path, total)
        if problem:
            _use_all(v, f"{path}.{total}", formula)
            v.problems.append(problem)
        else:
            _validate_total_formula(v, f"{path}.{total}", formula)
    items_of = {total: set(formula["items"]) for total, formula in totals.items()
                if isinstance(formula, dict) and isinstance(formula.get("items"), dict)}
    conditioning, _ = v.peek("conditioning.columns")
    for total in totals:
        if total in items_of.get(total, set()):
            v.problems.append(f"{path}.{total}: a total cannot be one of its own items")
        users = [other for other, items in items_of.items() if other != total and total in items]
        if users:
            v.problems.append(f"{path}.{total}: a total cannot be an item of another total ({', '.join(users)}): "
                              "it is not generated")
        if isinstance(conditioning, list) and total in conditioning:
            v.problems.append(f"{path}.{total}: a total cannot be a conditioning column (conditioning.columns): it "
                              "is not trained")


def _check_continuous_tail_score(v: _Validator) -> None:
    """The settings only the continuous VAE score has: decoded_values, tail_weight and tail_levels.

    Args:
        v (_Validator): The validator holding the raw config; it collects the problems.
    """
    path = "vae.continuous_score"
    v.choice(f"{path}.decoded_values", DECODED_VALUES)
    v.number(f"{path}.tail_weight", minimum=0)
    levels = v.numbers(f"{path}.tail_levels", minimum=0, min_open=True)
    if levels is not None and (not levels or any(level >= 0.5 for level in levels)):
        v.problems.append(f"{path}.tail_levels: expected a non-empty list of numbers > 0 and < 0.5, got {levels!r}")


def _check_ordinal_expected_level(v: _Validator) -> None:
    """vae.categorical_training.ordinal_expected_level; a config written before it stops with the line to add.

    Args:
        v (_Validator): The validator holding the raw config; it collects the problems.
    """
    path = "vae.categorical_training.ordinal_expected_level"
    if v.peek(path)[1]:
        v.choice(path, ORDINAL_EXPECTED_LEVELS)
    else:
        v.problems.append(ORDINAL_EXPECTED_LEVEL_ABSENT)


def _check_continuous_reconstruction(v: _Validator) -> None:
    """The settings of how the continuous VAE rebuilds its columns: min_component_std and reconstruction_average.

    A config written before them stops with a message giving the line that keeps its behaviour.

    Args:
        v (_Validator): The validator holding the raw config; it collects the problems.
    """
    path = "vae.continuous_training"
    if v.peek(f"{path}.min_component_std")[1]:
        v.number(f"{path}.min_component_std", minimum=0)
    else:
        v.problems.append(MIN_COMPONENT_STD_ABSENT)
    if v.peek(f"{path}.reconstruction_average")[1]:
        v.choice(f"{path}.reconstruction_average", RECONSTRUCTION_AVERAGES)
    else:
        v.problems.append(RECONSTRUCTION_AVERAGE_ABSENT)


def _validate(v: _Validator) -> None:
    """Check every key of the config, section by section (problems are recorded in v).

    Args:
        v (_Validator): The validator holding the raw config; it collects the problems.
    """
    # ---- run
    v.text("run.name", NAME_RE, "letters, digits, _ and -")

    # ---- input
    mode = v.choice("input.mode", ("single", "tables"))
    v.text("input.patient_id_prefix", IDENT_RE, "letters, digits and _")
    patient_id_name = v.text("input.patient_id_name", LOWER_IDENT_RE, "lower-case letters, digits and _")
    types_file, found = v.peek("input.types_file")
    if not found:
        v.problems.append("input.types_file: required (write 'types_file: null' to read the types "
                          "from row 2 of each CSV)")
    elif types_file is not None and (not isinstance(types_file, str) or not types_file.strip()):
        v.problems.append(f"input.types_file: expected the path of a types file, or null, got {types_file!r}")
    _validate_missing_values(v)
    _validate_text_cells(v)
    if mode == "single":
        v.text("input.csv")
        v.ignore("input.dir")
        v.ignore("input.visit")
    elif mode == "tables":
        v.text("input.dir")
        v.ignore("input.csv")
        visit, found = v.peek("input.visit")
        if not found:
            v.problems.append("input.visit: required in 'tables' mode "
                              "(write 'visit: null' if the tables already have one row per patient)")
        elif visit is not None:
            if not isinstance(visit, dict):
                v.problems.append(f"input.visit: expected a section or null, got {visit!r}")
            else:
                v.text("input.visit.table")
                v.text("input.visit.column")
                v.scalar("input.visit.value")
                v.text("input.visit.key_prefix", IDENT_RE, "letters, digits and _")
                key_name = v.text("input.visit.key_name", LOWER_IDENT_RE, "lower-case letters, digits and _")
                if key_name is not None and key_name == patient_id_name:
                    v.problems.append("input.visit.key_name must differ from input.patient_id_name")
    else:
        # mode missing or invalid (already reported): do not flag the mode-specific keys
        for key in ("input.csv", "input.dir", "input.visit"):
            v.ignore(key)

    # ---- preprocessing
    v.number("preprocessing.max_missing", minimum=0, maximum=1, min_open=True)
    v.number("preprocessing.max_dominance", minimum=0, maximum=1, min_open=True)
    clip, found = v.peek("preprocessing.clip_percentiles")
    ok = (isinstance(clip, list) and len(clip) == 2
          and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in clip)
          and 0 <= clip[0] < clip[1] <= 100)
    if not ok:
        v.problems.append("preprocessing.clip_percentiles: expected [lower, upper] "
                          f"with 0 <= lower < upper <= 100, got {clip!r}")
    v.choice("preprocessing.normal_score", NORMAL_SCORES)
    v.choice("preprocessing.continuous_dominance", CONTINUOUS_DOMINANCE)
    v.choice("preprocessing.column_rules", COLUMN_RULES)
    min_observed, found = v.peek("preprocessing.min_observed")
    if not found:
        v.problems.append("preprocessing.min_observed: required (a number of patients, or null for no minimum)")
    elif min_observed is not None and (isinstance(min_observed, bool) or not isinstance(min_observed, int)
                                       or min_observed < 1):
        v.problems.append(f"preprocessing.min_observed: expected an integer >= 1, or null, got {min_observed!r}")
    v.integer("preprocessing.quantile_transformer.n_quantiles", minimum=2)
    v.integer("preprocessing.quantile_transformer.seed")

    # ---- conditioning
    v.names("conditioning.columns", "column names: letters, digits and _")
    v.number("conditioning.aux_weight", minimum=0)

    # ---- vae
    v.names("vae.search_phases", "phase names, e.g. phase1")
    for kind in ("categorical", "continuous"):
        for key in SEARCH_KEYS[kind]:
            integer, minimum, min_open = SEARCH_SETTINGS[key]
            v.numbers(f"vae.{kind}_search.{key}", integer, minimum, min_open)
            # fallback value of the same setting, used only if its search phase is skipped
            if integer:
                v.integer(f"vae.{kind}_fallback.{key}", minimum)
            else:
                v.number(f"vae.{kind}_fallback.{key}", minimum, min_open=min_open)
        for key in TRAINING_KEYS[kind]:
            integer, minimum, min_open, maximum = TRAINING_SETTINGS[key]
            if integer:
                v.integer(f"vae.{kind}_training.{key}", minimum)
            else:
                v.number(f"vae.{kind}_training.{key}", minimum, maximum, min_open)
        if kind == "categorical":
            v.choice("vae.categorical_training.beta_error_sign", BETA_ERROR_SIGNS)
            _check_ordinal_expected_level(v)
        elif v.peek("vae.continuous_training.missing_head_input")[1]:
            v.choice("vae.continuous_training.missing_head_input", MISSING_HEAD_INPUTS)
        else:
            v.problems.append(MISSING_HEAD_INPUT_ABSENT)
        for key in SCORE_KEYS:
            minimum, min_open = SCORE_SETTINGS[key]
            v.number(f"vae.{kind}_score.{key}", minimum, min_open=min_open)
        if kind == "continuous":
            _check_continuous_reconstruction(v)
            _check_continuous_tail_score(v)

    # ---- fusion
    hidden_dim = v.integer("fusion.hidden_dim", minimum=1)
    nhead = v.integer("fusion.nhead", minimum=1)
    token_dim = v.integer("fusion.token_dim", minimum=1)
    v.integer("fusion.max_tokens", minimum=1)
    v.number("fusion.dropout", minimum=0, maximum=0.999)
    v.integer("fusion.epochs", minimum=1)
    v.integer("fusion.batch_size", minimum=1)
    v.number("fusion.lr", minimum=0, min_open=True)
    v.number("fusion.lr_final_ratio", minimum=0, maximum=1)
    v.number("fusion.grad_clip", minimum=0, min_open=True)
    v.number("fusion.loss_recon_weight", minimum=0)
    v.integer("fusion.seed", minimum=0)
    # the attention heads split the token width and the feed-forward width evenly
    if nhead and token_dim and token_dim % nhead:
        v.problems.append(f"fusion.token_dim: {token_dim} is not divisible by fusion.nhead ({nhead})")
    if nhead and hidden_dim and hidden_dim % nhead:
        v.problems.append(f"fusion.hidden_dim: {hidden_dim} is not divisible by fusion.nhead ({nhead})")

    # ---- diffusion
    v.names("diffusion.search_phases", "phase names, e.g. phase1")
    # candidate values of the diffusion search (several = searched, one = fixed)
    v.numbers("diffusion.search.steps", integer=True, minimum=1)
    v.numbers("diffusion.search.num_timesteps", integer=True, minimum=1)
    v.numbers("diffusion.search.lr", minimum=0, min_open=True)
    v.choices("diffusion.search.scheduler", DIFFUSION_SCHEDULERS)
    hidden_layers, _ = v.peek("diffusion.search.hidden_layers")
    if not (isinstance(hidden_layers, list) and hidden_layers and all(_is_layer_list(h) for h in hidden_layers)):
        v.problems.append("diffusion.search.hidden_layers: expected a list of candidate denoisers, each a list of "
                          f"layer widths (integers >= 1), e.g. [[512, 512], [1024, 1024, 1024]], got {hidden_layers!r}")
    # values used when a phase is skipped, and in phase 1 for the settings not searched yet
    v.integer("diffusion.fallback.steps", minimum=1)
    v.integer("diffusion.fallback.num_timesteps", minimum=1)
    v.number("diffusion.fallback.lr", minimum=0, min_open=True)
    v.choice("diffusion.fallback.scheduler", DIFFUSION_SCHEDULERS)
    hidden_layers, _ = v.peek("diffusion.fallback.hidden_layers")
    if not _is_layer_list(hidden_layers):
        v.problems.append("diffusion.fallback.hidden_layers: expected a list of layer widths (integers >= 1), "
                          f"e.g. [1024, 1024, 1024], got {hidden_layers!r}")
    # number of synthetic patients: a number, or "real" = as many as real patients
    num_samples, _ = v.peek("diffusion.num_samples")
    if not (num_samples == "real" or (isinstance(num_samples, int) and not isinstance(num_samples, bool) and num_samples >= 1)):
        v.problems.append(f'diffusion.num_samples: expected an integer >= 1 or "real", got {num_samples!r}')
    v.boolean("diffusion.use_min_snr")
    v.number("diffusion.snr_gamma", minimum=0, min_open=True)
    v.number("diffusion.correlation_weight", minimum=0)
    v.number("diffusion.cfg_scale", minimum=1)
    v.choice("diffusion.gaussian_parametrization", ("x0", "eps"))
    v.choice("diffusion.gaussian_loss_type", ("mse", "kl"))
    v.number("diffusion.dropout", minimum=0, maximum=0.999)
    v.integer("diffusion.batch_size", minimum=1)
    v.number("diffusion.weight_decay", minimum=0)
    v.integer("diffusion.seed", minimum=0)
    v.number("diffusion.p_uncond", minimum=0, maximum=0.999)
    v.integer("diffusion.sample_batch_size", minimum=1)
    clip_low = v.number("diffusion.clip_low")
    clip_high = v.number("diffusion.clip_high")
    if clip_low is not None and clip_high is not None and float(clip_low) >= float(clip_high):
        v.problems.append(f"diffusion.clip_low ({clip_low}) must be lower than diffusion.clip_high ({clip_high})")
    val_fraction = v.number("diffusion.val_fraction", minimum=0, maximum=0.99)
    test_fraction = v.number("diffusion.test_fraction", minimum=0, maximum=0.99)
    if val_fraction is not None and test_fraction is not None and float(val_fraction) + float(test_fraction) >= 1:
        v.problems.append("diffusion.val_fraction + diffusion.test_fraction must be below 1 (the rest trains the model)")
    v.number("diffusion.score_latent_weight", minimum=0)
    v.number("diffusion.score_tail_weight", minimum=0)
    v.number("diffusion.tail_weighting.alpha", minimum=0)
    v.integer("diffusion.tail_weighting.cap", minimum=1)
    v.number("diffusion.tail_weighting.level", minimum=0, maximum=0.499, min_open=True)
    v.boolean("diffusion.tail_weighting.include_ordinal")
    tail_levels = v.numbers("diffusion.score_tail_levels", minimum=0, min_open=True)
    if tail_levels is not None and any(level >= 0.5 for level in tail_levels):
        v.problems.append(f"diffusion.score_tail_levels: expected numbers > 0 and < 0.5, got {tail_levels!r}")

    # ---- decoding
    v.boolean("decoding.sample_cats")
    v.boolean("decoding.sample_ords")
    v.number("decoding.cat_temp", minimum=0, min_open=True)
    v.number("decoding.ord_temp", minimum=0, min_open=True)
    v.integer("decoding.seed", minimum=0)
    v.boolean("decoding.checks_draw")
    v.number_or_null("decoding.cont_std_max", minimum=0, min_open=True)
    v.number_or_null("decoding.block_std_max_ratio", minimum=0, min_open=True)
    _validate_derived_columns(v)

    # ---- report (HTML report of the synthetic data, last stage)
    v.number("report.corr_threshold", minimum=0, maximum=2)
    v.choice("report.threshold_mode", ("above", "below"))
    v.choice("report.corr_method", ("pearson", "spearman", "kendall"))
    v.integer("report.max_pairs", minimum=1)
    # global scores of the report (accuracy, similarity, distances)
    v.integer("report.accuracy_bins", minimum=2)
    v.integer("report.accuracy_max_pairs", minimum=1)
    v.integer("report.accuracy_max_triples", minimum=1)
    v.integer("report.discriminator_folds", minimum=2)
    v.integer("report.match_decimals", minimum=0)
    v.integer("report.seed", minimum=0)

    # ---- privacy (exact matches, DCR/NNDR against a held-out baseline, membership-inference attack)
    v.number("privacy.holdout_frac", minimum=0, maximum=0.99, min_open=True)
    v.integer("privacy.n_shadow_splits", minimum=1)
    v.integer("privacy.k_density", minimum=2)
    v.integer("privacy.decimals", minimum=0)
    v.integer("privacy.seed", minimum=0)

    # ---- tails (extreme values of the continuous variables, step evaluate_tails)
    levels = v.numbers("tails.levels", minimum=0, min_open=True)
    if levels is not None and not (levels and all(x < 0.5 for x in levels)):
        v.problems.append(f"tails.levels: expected a non-empty list of numbers > 0 and < 0.5, got {levels!r}")
    # real quantiles further out than p1 / p99 are close to single patients' values: not stored
    quantiles = v.numbers("tails.quantiles", minimum=0.01)
    if quantiles is not None and not (quantiles and all(x <= 0.99 for x in quantiles)):
        v.problems.append(f"tails.quantiles: expected a non-empty list of numbers between 0.01 and 0.99, got {quantiles!r}")
    v.number("tails.tail_wasserstein_cut", minimum=0, maximum=0.5, min_open=True)
    v.integer("tails.bootstrap", minimum=1)
    v.integer("tails.worst_n", minimum=1)
    v.integer("tails.seed", minimum=0)
    # thresholds of the sentences written above the tables
    v.number("tails.lost_ratio", minimum=0, maximum=1, min_open=True)
    v.number("tails.stage_drop", minimum=0, maximum=1, min_open=True)
    v.number("tails.heavy_ratio", minimum=1, min_open=True)
    v.number("tails.large_shift", minimum=0, min_open=True)


def _leaves(node: dict, prefix: str = "") -> set[str]:
    """Dotted paths of all the values of a nested dict (an empty section counts as a value).

    Args:
        node (dict): A (part of the) config.
        prefix (str): Dotted path of node itself ("" for the whole config).

    Returns:
        set[str]: The dotted paths, e.g. {"fusion.epochs", ...}.
    """
    out = set()
    for key, val in node.items():
        path = f"{prefix}{key}"
        if isinstance(val, dict) and val:
            out |= _leaves(val, path + ".")
        else:
            out.add(path)
    return out


def _as_code_list(codes: object) -> list:
    """Missing codes as a list: one code written alone becomes a list of one.

    Args:
        codes (object): One code or a list of codes, as validated.

    Returns:
        list: The codes.
    """
    return list(codes) if isinstance(codes, list) else [codes]


def _typed(raw: dict, floats: set[str]) -> dict:
    """A copy of the validated config where every value has the Python type the steps expect.

    - A number() value is a float: YAML reads 3e-4 as the text "3e-4" and 2 as the int 2;
      the steps get 0.0003 and 2.0 (exactly what argparse type=float gave the original scripts).
    - clip_percentiles are floats, for the same reason.
    - input.missing_values: each type, and each column of columns, gets a list of codes (one code written alone
      becomes a list of one).
    - The VAE blocks (vae.*_training, *_score, *_fallback) keep int vs float as written,
      only numeric text becomes a float: that is what the original pipeline sent them.
    The raw dict is not changed: it is what gets saved next to the results.

    Args:
        raw (dict): The validated config, as read from the YAML file (after --set).
        floats (set[str]): Dotted paths of the values read with number().

    Returns:
        dict: The typed copy.
    """
    typed = copy.deepcopy(raw)
    for path in floats:
        *parents, last = path.split(".")
        node = typed
        for part in parents:
            node = node[part]
        value = node[last]
        if path.startswith("vae."):
            node[last] = float(value) if isinstance(value, str) else value
        else:
            node[last] = float(value)
    pre = typed["preprocessing"]
    pre["clip_percentiles"] = [float(x) for x in pre["clip_percentiles"]]
    missing = typed["input"]["missing_values"]
    for key, codes in missing.items():             # one code is a list of one
        if key == MISSING_VALUE_COLUMNS:
            missing[key] = {name: _as_code_list(c) for name, c in codes.items()}
        else:
            missing[key] = _as_code_list(codes)
    return typed


def _to_namespace(node: object) -> object:
    """Nested dicts -> nested attributes (cfg.vae.z_dim).

    Args:
        node (object): A dict (converted recursively) or a value (returned as it is).

    Returns:
        object: A SimpleNamespace for a dict, else the value.
    """
    if isinstance(node, dict):
        return SimpleNamespace(**{k: _to_namespace(v) for k, v in node.items()})
    return node


def _apply_override(raw: dict, item: str) -> None:
    """--set section.key=value (the value is read as YAML: 128, 2.0, true, [a, b]).

    Args:
        raw (dict): The raw config, changed in place.
        item (str): One override, "section.key=value".

    Raises:
        ConfigError: If item has no "=" or its value is not valid YAML.
    """
    if "=" not in item:
        raise ConfigError([f"--set {item!r}: expected key=value"])
    key, text = item.split("=", 1)
    try:
        value = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise ConfigError([f"--set {item!r}: invalid value ({e})"])
    node = raw
    *parents, last = key.strip().split(".")
    for part in parents:
        if not isinstance(node.get(part), dict):
            node[part] = {}
        node = node[part]
    node[last] = value


def _read_config(path: str, overrides: tuple[str, ...] | list[str] = ()) -> Config:
    """Return the validated config as nested attributes (cfg.fusion.epochs, ...).

    Every value has the Python type the steps expect (see _typed). The raw dictionary,
    with overrides applied, is available as cfg.raw so that it can be saved next to the results.

    Args:
        path (str): The YAML run config.
        overrides (tuple[str, ...] | list[str]): --set overrides, each "section.key=value".

    Returns:
        Config: The validated config (cfg.raw: the raw dict).

    Raises:
        ConfigError: With every problem found (missing, invalid or unknown keys, unreadable file).
    """
    # 1. read the YAML file
    if not os.path.isfile(path):
        raise ConfigError([f"config file not found: {path}"])
    try:
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise ConfigError([f"{path} is not valid YAML: {e}"])
    if not isinstance(raw, dict):
        raise ConfigError([f"{path} must be a YAML file with sections (run:, input:, ...): "
                           "copy run.config.example.yaml and fill it in"])
    # 2. apply the --set overrides
    for item in overrides:
        _apply_override(raw, item)

    # 3. validate every key; keys never read are unknown (typo protection)
    validator = _Validator(raw)
    _validate(validator)
    problems = validator.problems
    problems += [f"{p}: unknown key (typo? see run.config.example.yaml)"
                 for p in sorted(_leaves(raw) - validator.used)]
    if problems:
        raise ConfigError(problems)

    # 4. nested attributes with typed values, plus the raw dict (saved next to the results)
    cfg = _to_namespace(_typed(raw, validator.floats))
    cfg.raw = raw
    return cfg


def as_dict(block: SimpleNamespace) -> dict:
    """A config block (e.g. cfg.vae.categorical_training) as a new dict.

    Args:
        block (SimpleNamespace): A section of the loaded config.

    Returns:
        dict: Its keys and values (a copy: changing it does not change the config).
    """
    return dict(vars(block))


def load_config(path: str, overrides: tuple[str, ...] | list[str] = ()) -> Config:
    """Read and validate the run config; stop with every problem listed if it is invalid.

    Args:
        path (str): The YAML run config.
        overrides (tuple[str, ...] | list[str]): --set overrides, each "section.key=value".

    Returns:
        Config: The validated config, every value with its Python type (cfg.raw: the raw dict).
    """
    try:
        return _read_config(path, overrides)
    except ConfigError as error:
        message = f"ERROR: invalid config ({len(error.problems)} problem(s)):\n  - " + "\n  - ".join(error.problems)
        if any("required (missing or empty)" in p for p in error.problems):
            message += ("\n\nPlease update your config: add the missing keys, with the values of "
                        "run.config.example.yaml (they keep the behaviour of runs made before the key existed).")
        sys.exit(message)


def _git_commit(root: Path = Path(".")) -> str | None:
    """The commit checked out in the repository, read from the .git folder.

    Args:
        root (Path): Repository root.

    Returns:
        str | None: The commit hash, or None if it cannot be read.
    """
    git = root / ".git"
    try:
        head = (git / "HEAD").read_text().strip()
        if not head.startswith("ref: "):
            return head                                         # detached HEAD: the commit itself
        ref = head[len("ref: "):]
        if (git / ref).is_file():
            return (git / ref).read_text().strip()
        for line in (git / "packed-refs").read_text().splitlines():
            if line.endswith(" " + ref):
                return line.split()[0]
    except OSError:
        pass
    return None


def save_config(cfg: Config, experiment: object, argv: list[str]) -> None:
    """Write the config used (after --set overrides) into the experiment folder, as config.yaml.

    The types file (input.types_file), if any, is copied next to it as types.yaml.

    Args:
        cfg (Config): The run config (its raw dict is written, exactly as read).
        experiment (Experiment): The experiment folder (deepsynth/experiment.py).
        argv (list[str]): The command-line arguments of the run.
    """
    header = [
        "# Settings used for this run (the config file after any --set override).",
        f"# Date    : {datetime.datetime.now():%Y-%m-%d %H:%M:%S}",
        f"# Command : python run_pipeline.py {shlex.join(argv)}",
        f"# Git     : {_git_commit() or 'unknown'}",
        f"# Python  : {platform.python_version()}",
        "",
    ]
    body = yaml.safe_dump(cfg.raw, sort_keys=False, allow_unicode=True)
    (experiment.root / "config.yaml").write_text("\n".join(header) + body, encoding="utf-8")
    # The config only holds the path of the types file: keep a copy, so that the run stays a
    # complete record even if that file is edited later.
    if cfg.input.types_file is not None:
        shutil.copyfile(cfg.input.types_file, experiment.types_yaml)
