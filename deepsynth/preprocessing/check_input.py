"""deepsynth/preprocessing/check_input.py

Check the input files against the run config, before anything runs, so that a mistake fails in
seconds instead of after hours of training. Nothing is executed and no patient data is printed.

    check_input(cfg)                            the names row, the types (type row or types file), the
                                                patient id, the visit table and the conditioning columns
                                                of the input files. Returns (errors, warnings); errors
                                                stop the run.
    describe_checks(cfg, errors, warnings)      the input of the run and the result of the checks,
                                                one OK / ERROR line each (printed by run_pipeline.py).
"""

import csv
import os

from deepsynth.config import Config
from deepsynth.preprocessing.data_types_file import check_csv_against_types, read_types_file

Types = dict[str, dict[str, str] | None]            # the content of a types file (see read_types_file)

VALID_TYPES = {"cat", "ord", "continue", "heure"}   # type labels of the input format
HEADER_SCAN_ROWS = 20                               # rows searched for the names row
SAMPLE_BYTES = 200_000                              # bytes read to guess the encoding


def _encoding(path: str) -> str:
    """Guess the text encoding of a CSV from its first bytes.

    Args:
        path (str): The CSV file.

    Returns:
        str: "utf-8-sig", "cp1252" or "latin-1".
    """
    with open(path, "rb") as f:
        head = f.read(SAMPLE_BYTES)
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            head[:-4].decode(enc)       # the last bytes may cut a multi-byte character
            return enc
        except UnicodeDecodeError:
            continue
    return "latin-1"


def guess_format(path: str) -> tuple[str, str]:
    """Guess the text encoding and the separator of a CSV.

    The separator is the one of tab, ";" and "," that is the most frequent in the first line.

    Args:
        path (str): The CSV file.

    Returns:
        tuple[str, str]: (encoding, separator).
    """
    enc = _encoding(path)
    with open(path, encoding=enc, errors="replace", newline="") as f:
        first = f.readline()
    return enc, max(("\t", ";", ","), key=first.count)


def read_header(path: str) -> tuple[list[str], list[str]]:
    """Return (names, types) of a CSV: the names row and the row right under it.

    Same rule as the preprocessing step: the names row is the first row with
    more than one non-empty cell. Both are lower-cased and stripped.

    Args:
        path (str): The CSV file.

    Returns:
        tuple[list[str], list[str]]: The column names and the type cells ([], [] if none found).
    """
    enc, sep = guess_format(path)
    with open(path, encoding=enc, errors="replace", newline="") as f:
        rows = []
        for i, row in enumerate(csv.reader(f, delimiter=sep)):
            rows.append([c.strip().lower() for c in row])
            if i + 1 >= HEADER_SCAN_ROWS:
                break
    for i, row in enumerate(rows):
        if sum(1 for c in row if c) > 1:
            types = rows[i + 1] if i + 1 < len(rows) else []
            return row, types
    return [], []


def _typed(names: list[str], types: list[str]) -> dict[str, str]:
    """{column: type} for the columns whose type cell is a valid type.

    Args:
        names (list[str]): Column names.
        types (list[str]): Type cells, in the same order.

    Returns:
        dict[str, str]: Column -> type, for the typed columns only.
    """
    return {n: t for n, t in zip(names, types) if t in VALID_TYPES}


def _listed_typed(listed: dict[str, str]) -> dict[str, str]:
    """{column: type} for the columns of a types-file entry that have a type (not ignore).

    Args:
        listed (dict[str, str]): The entry of one CSV in the types file.

    Returns:
        dict[str, str]: Column -> type, for the typed columns only.
    """
    return {n: t for n, t in listed.items() if t in VALID_TYPES}


def _load_types(cfg: Config, errors: list[str]) -> Types | None:
    """Read the types file of the config, if there is one.

    Args:
        cfg (Config): The run config.
        errors (list[str]): Problems found, appended to.

    Returns:
        Types | None: The types file, or None if input.types_file is null or the file has a problem.
    """
    if cfg.input.types_file is None:
        return None
    try:
        return read_types_file(cfg.input.types_file)
    except ValueError as e:
        errors.extend(f"input.types_file: {line}" for line in str(e).splitlines())
        return None


def _check_id_column(cfg: Config, where: str, names: list[str], typed: dict[str, str],
                     errors: list[str]) -> None:
    """The patient id is not a variable (no type), and no other column may have input.patient_id_name.

    Args:
        cfg (Config): The run config.
        where (str): The file checked, for the messages.
        names (list[str]): Its column names.
        typed (dict[str, str]): Its typed columns.
        errors (list[str]): Problems found, appended to.
    """
    id_col = next((n for n in names if n.startswith(cfg.input.patient_id_prefix)), None)
    if id_col is None:
        return
    if id_col in typed:
        errors.append(f"{where}: the patient-id column '{id_col}' has the type '{typed[id_col]}'; "
                      "the patient id is not a variable: leave its cell in the type row empty")
    if id_col != cfg.input.patient_id_name and cfg.input.patient_id_name in names:
        errors.append(f"{where}: a column is already named '{cfg.input.patient_id_name}' "
                      "(input.patient_id_name): choose another name")


def _check_conditioning(cfg: Config, typed_columns: dict[str, str],
                        errors: list[str], warnings: list[str]) -> None:
    """Every conditioning column must be present in the input and typed.

    Args:
        cfg (Config): The run config.
        typed_columns (dict[str, str]): Typed columns of the whole input.
        errors (list[str]): Problems found, appended to.
        warnings (list[str]): Warnings, appended to.
    """
    for col in cfg.conditioning.columns:
        kind = typed_columns.get(col)
        if kind is None:
            errors.append(
                f"conditioning.columns: '{col}' is not a typed column of the input "
                "(missing, or its cell in the type row is empty, so it would be dropped)")
        elif kind not in ("cat", "ord"):
            errors.append(f"conditioning.columns: '{col}' is typed '{kind}'; conditioning needs 'cat' or 'ord'")
        elif kind == "ord":
            warnings.append(f"conditioning.columns: '{col}' is typed 'ord': it conditions the diffusion model "
                            "but not the cat VAE's auxiliary heads (those need 'cat')")


def _check_single(cfg: Config, types_file: Types | None, errors: list[str], warnings: list[str]) -> None:
    """Checks for input.mode 'single': one CSV.

    Args:
        cfg (Config): The run config.
        types_file (Types | None): The types file (None: the types are row 2 of the CSV).
        errors (list[str]): Problems found, appended to.
        warnings (list[str]): Warnings, appended to.
    """
    path = cfg.input.csv
    if not os.path.isfile(path):
        errors.append(f"input.csv: file not found: {path}")
        return
    names, types = read_header(path)
    if types_file is None:
        typed = _typed(names, types)
        if not typed:
            errors.append(f"input.csv: no type row found in {path}: the row under the column names "
                          f"must hold one of {sorted(VALID_TYPES)} for each variable to use")
            return
    else:
        name = os.path.basename(path)
        if types_file.get(name) is None:
            errors.append(f"input.csv: '{name}' is not in the types file {cfg.input.types_file}, "
                          "or is set to ignore: there is nothing to model")
            return
        errors.extend(check_csv_against_types(f"input.csv ({name})", names, types, types_file[name]))
        typed = _listed_typed(types_file[name])
        if not typed:
            errors.append(f"input.csv: no column of '{name}' has a type in the types file")
            return
    if not any(n.startswith(cfg.input.patient_id_prefix) for n in names):
        errors.append(f"input.csv: no column starting with '{cfg.input.patient_id_prefix}' "
                      "(input.patient_id_prefix) in the names row")
    _check_id_column(cfg, "input.csv", names, typed, errors)
    _check_conditioning(cfg, typed, errors, warnings)


def _check_tables(cfg: Config, types_file: Types | None, errors: list[str], warnings: list[str]) -> None:
    """Checks for input.mode 'tables': a folder of CSVs and an optional visit table.

    Args:
        cfg (Config): The run config.
        types_file (Types | None): The types file (None: the types are row 2 of each CSV).
        errors (list[str]): Problems found, appended to.
        warnings (list[str]): Warnings, appended to.
    """
    folder = cfg.input.dir
    if not os.path.isdir(folder):
        errors.append(f"input.dir: folder not found: {folder}")
        return
    pid, visit = cfg.input.patient_id_prefix, cfg.input.visit

    if visit is not None:
        vpath = os.path.join(folder, visit.table)
        if not os.path.isfile(vpath):
            errors.append(f"input.visit.table: file not found in input.dir: {vpath}")
        else:
            vnames, _ = read_header(vpath)
            for what, ok in (
                (f"a column starting with '{pid}'", any(n.startswith(pid) for n in vnames)),
                (f"a column starting with '{visit.key_prefix}'", any(n.startswith(visit.key_prefix) for n in vnames)),
                (f"the column '{visit.column.lower()}'", visit.column.lower() in vnames),
            ):
                if not ok:
                    errors.append(f"input.visit.table: {visit.table} has no {what} (columns: {vnames})")

    typed_columns, used_tables = {}, 0
    csv_files = sorted(f for f in os.listdir(folder) if f.endswith(".csv"))
    if types_file is not None:
        for name in sorted(set(types_file) - set(csv_files)):
            warnings.append(f"{name}: in the types file but not in input.dir")
    for fname in csv_files:
        if visit is not None and fname == visit.table:
            continue
        if types_file is not None and fname not in types_file:
            warnings.append(f"{fname}: not in the types file, the table will be skipped")
            continue
        if types_file is not None and types_file[fname] is None:
            continue                                     # set to ignore: skipped on purpose
        names, types = read_header(os.path.join(folder, fname))
        if types_file is None:
            typed = _typed(names, types)
        else:
            errors.extend(check_csv_against_types(fname, names, types, types_file[fname]))
            typed = _listed_typed(types_file[fname])
        if not typed:
            warnings.append(f"{fname}: no typed column, the table will be skipped")
            continue
        if not any(n.startswith(pid) for n in names):
            warnings.append(f"{fname}: no column starting with '{pid}', the table will be skipped")
            continue
        if visit is not None and not any(n.startswith(visit.key_prefix) for n in names):
            warnings.append(f"{fname}: no column starting with '{visit.key_prefix}': "
                            "all its rows are kept (no visit filter)")
        used_tables += 1
        _check_id_column(cfg, fname, names, typed, errors)
        for col, kind in typed.items():
            typed_columns.setdefault(col, kind)
    if used_tables == 0:
        errors.append(f"input.dir: no usable table in {folder} (typed columns and a '{pid}' column)")
        return
    _check_conditioning(cfg, typed_columns, errors, warnings)


def check_input(cfg: Config) -> tuple[list[str], list[str]]:
    """Check the input files against the config.

    Args:
        cfg (Config): The run config.

    Returns:
        tuple[list[str], list[str]]: (errors, warnings). Errors stop the run.
    """
    errors, warnings = [], []
    types_file = _load_types(cfg, errors)
    if errors:
        return errors, warnings                      # the types file itself has a problem
    if cfg.input.mode == "single":
        _check_single(cfg, types_file, errors, warnings)
    else:
        _check_tables(cfg, types_file, errors, warnings)
    return errors, warnings


def _types_usage(cfg: Config) -> list[str]:
    """With a types file: one line per CSV it uses, with how many of its columns are used.

    Leaving columns out of the types file is allowed and silent: these lines make it visible.
    A problem with the files is not repeated here (check_input reports it).

    Args:
        cfg (Config): The run config (input.types_file is not null).

    Returns:
        list[str]: E.g. "  demography.csv  52 column(s) used, 940 not used (ignore or not listed)".
    """
    try:
        types_file = read_types_file(cfg.input.types_file)
    except ValueError:
        return []
    inp = cfg.input
    if inp.mode == "single":
        paths = [inp.csv]
    elif os.path.isdir(inp.dir):
        visit_table = inp.visit.table if inp.visit is not None else None
        paths = [os.path.join(inp.dir, f) for f in sorted(os.listdir(inp.dir))
                 if f.endswith(".csv") and f != visit_table]
    else:
        paths = []
    lines = []
    for path in paths:
        listed = types_file.get(os.path.basename(path))
        if listed is None or not os.path.isfile(path):
            continue
        names = [n for n in read_header(path)[0] if n]
        used = sum(listed.get(n) in VALID_TYPES for n in names)
        lines.append(f"  {os.path.basename(path)}  {used} column(s) used, {len(names) - used} not used "
                     "(ignore or not listed)")
    return lines


def describe_checks(cfg: Config, errors: list[str], warnings: list[str]) -> str:
    """The input of the run and the result of the checks, in a few readable lines.

    The config line is always OK: an invalid config already stopped the run in load_config.

    Args:
        cfg (Config): The run config.
        errors (list[str]): The errors of check_input.
        warnings (list[str]): The warnings of check_input.

    Returns:
        str: The lines to print, e.g. "  OK     input       files match the config (0 warnings)".
    """
    inp = cfg.input
    if inp.mode == "single":
        source = f"single CSV  {inp.csv}"
    else:
        visit = ("no visit filter" if inp.visit is None
                 else f"visit kept: {inp.visit.column} == {inp.visit.value}, listed in {inp.visit.table}")
        source = f"folder of tables  {inp.dir}  ({visit})"
    lines = [
        f"Input        : {source}  (patient id: {inp.patient_id_prefix}*)",
        f"Conditioning : {', '.join(cfg.conditioning.columns) or 'none'}",
    ]
    if inp.types_file is not None:
        lines.append(f"Types        : {inp.types_file}")
        lines += _types_usage(cfg)
    lines += [
        "",
        "Verification",
        "  OK     config      every key is present and valid",
    ]
    if errors:
        lines.append(f"  ERROR  input       {len(errors)} problem{'s' if len(errors) != 1 else ''}:")
        lines += [f"           - {e}" for e in errors]
    else:
        lines.append(f"  OK     input       files match the config "
                     f"({len(warnings)} warning{'s' if len(warnings) != 1 else ''})")
    lines += [f"           - warning: {w}" for w in warnings]
    return "\n".join(lines)
