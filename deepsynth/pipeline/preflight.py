"""deepsynth/pipeline/preflight.py

Checks run before any stage, so a mistake fails in seconds instead of after
hours of training. Nothing is executed and no patient data is loaded or printed.

Two groups of checks, each returning (errors, warnings). Errors stop the run.

  1. preflight(cfg)       the input files against the config (names row, type
                          row, patient id, visit table, conditioning columns).
  2. check_stages(stages) the stage scripts against the arguments the pipeline
                          gives them: the script exists, every argument given
                          exists in the script, every required argument is
                          given, and which path defaults the script would fall
                          back to because the pipeline does not give them.
"""

import ast
import csv
import os
from pathlib import Path
from typing import NamedTuple

from deepsynth.pipeline.config import Config
from deepsynth.pipeline.stages import Stage

VALID_TYPES = {"cat", "ord", "continue", "heure"}   # type labels of the input format
HEADER_SCAN_ROWS = 20                               # rows searched for the names row
SAMPLE_BYTES = 200_000                              # bytes read to guess the encoding


def _encoding(path: str) -> str:
    """Guess the text encoding of a CSV from its first bytes."""
    with open(path, "rb") as f:
        head = f.read(SAMPLE_BYTES)
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            head[:-4].decode(enc)       # the last bytes may cut a multi-byte character
            return enc
        except UnicodeDecodeError:
            continue
    return "latin-1"


def read_header(path: str) -> tuple[list[str], list[str]]:
    """Return (names, types) of a CSV: the names row and the row right under it.

    Same rule as the preprocessing script: the names row is the first row with
    more than one non-empty cell. Both are lower-cased and stripped.
    """
    enc = _encoding(path)
    with open(path, encoding=enc, errors="replace", newline="") as f:
        first = f.readline()
        f.seek(0)
        sep = max(("\t", ";", ","), key=first.count)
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
    """{column: type} for the columns whose type cell is a valid type."""
    return {n: t for n, t in zip(names, types) if t in VALID_TYPES}


def _check_id_column(cfg: Config, where: str, names: list[str], typed: dict[str, str],
                     errors: list[str]) -> None:
    """The patient id is not a variable (no type), and no other column may have input.patient_id_name."""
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
    """Every conditioning column must be present in the input and typed."""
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


def _check_single(cfg: Config, errors: list[str], warnings: list[str]) -> None:
    """Checks for input.mode 'single': one CSV."""
    path = cfg.input.csv
    if not os.path.isfile(path):
        errors.append(f"input.csv: file not found: {path}")
        return
    names, types = read_header(path)
    typed = _typed(names, types)
    if not typed:
        errors.append(f"input.csv: no type row found in {path}: the row under the column names "
                      f"must hold one of {sorted(VALID_TYPES)} for each variable to use")
        return
    if not any(n.startswith(cfg.input.patient_id_prefix) for n in names):
        errors.append(f"input.csv: no column starting with '{cfg.input.patient_id_prefix}' "
                      "(input.patient_id_prefix) in the names row")
    _check_id_column(cfg, "input.csv", names, typed, errors)
    _check_conditioning(cfg, typed, errors, warnings)


def _check_tables(cfg: Config, errors: list[str], warnings: list[str]) -> None:
    """Checks for input.mode 'tables': a folder of CSVs and an optional visit table."""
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
    for fname in sorted(os.listdir(folder)):
        if not fname.endswith(".csv") or (visit is not None and fname == visit.table):
            continue
        names, types = read_header(os.path.join(folder, fname))
        typed = _typed(names, types)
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


def preflight(cfg: Config) -> tuple[list[str], list[str]]:
    """Check the input files against the config. Returns (errors, warnings)."""
    errors, warnings = [], []
    if cfg.input.mode == "single":
        _check_single(cfg, errors, warnings)
    else:
        _check_tables(cfg, errors, warnings)
    return errors, warnings


# ---------------------------------------------------------------------------
# 2. Stage scripts against the arguments the pipeline gives them
# ---------------------------------------------------------------------------

PATH_SUFFIXES = (".csv", ".json", ".npy", ".npz", ".pth", ".pt", ".pkl", ".toml", ".txt", ".yaml")
_UNREADABLE = object()      # a default that is not a plain literal


def _literal(node: ast.AST) -> object:
    """The Python value of a literal in the code, or _UNREADABLE."""
    try:
        return ast.literal_eval(node)
    except (ValueError, SyntaxError):
        return _UNREADABLE


def read_script_arguments(script: str | Path) -> tuple[dict[str, dict], set[str], bool]:
    """Read how a script defines its command-line arguments, without running it.

    Returns (options, used, dynamic):
      options : {"--name": {"required": bool, "default": value, "action": str|None}}
      used    : names of every attribute the script reads (args.<name>, ...)
      dynamic : True if some argument is defined in a way that cannot be read
                statically (so "unknown argument" cannot be decided).
    """
    tree = ast.parse(Path(script).read_text(encoding="utf-8"))
    options, dynamic = {}, False
    definition_nodes = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
            definition_nodes.add(id(node))
            names = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
            if not node.args or len(names) != len(node.args):
                dynamic = True
                continue
            flags = [n for n in names if n.startswith("-")]
            if not flags:
                continue                       # positional argument
            kw = {k.arg: k.value for k in node.keywords}
            info = {
                "required": _literal(kw["required"]) is True if "required" in kw else False,
                "default": _literal(kw["default"]) if "default" in kw else None,
                "action": _literal(kw["action"]) if "action" in kw else None,
                "dest": _literal(kw["dest"]) if "dest" in kw else None,
                "help": _literal(kw["help"]) if "help" in kw else None,
            }
            for flag in flags:
                options[flag] = info
    used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    return options, used, dynamic


def _resolve(flag: str, options: dict[str, dict]) -> tuple[str | None, bool]:
    """argparse accepts an unambiguous prefix of a long option: return (option, abbreviated?)."""
    if flag in options:
        return flag, False
    matches = [o for o in options if o.startswith("--") and o.startswith(flag)]
    return (matches[0], True) if len(matches) == 1 else (None, len(matches) > 1)


# fallbacks: (stage, option, default path, exists in the repo?, help text of the argument)
# for every path default a script would use because the pipeline does not give that argument.
class StageReport(NamedTuple):
    """Result of check_stages."""
    n_scripts: int                 # distinct scripts found
    errors: list[str]              # problems that stop the run
    warnings: list[str]
    notes: list[str]
    fallbacks: list[tuple]         # (stage, option, default path, exists?, help text)


def check_stages(stages: list[Stage], root: str = ".") -> StageReport:
    """Check every stage script against the arguments the pipeline gives it."""
    errors, warnings, notes, fallbacks = [], [], [], []
    scripts_found = set()
    for stage in stages:
        script = Path(root) / stage.script
        if not script.is_file():
            errors.append(f"{stage.name}: script not found: {stage.script}")
            continue
        scripts_found.add(stage.script)
        options, used, dynamic = read_script_arguments(script)
        if not options:
            warnings.append(f"{stage.name}: could not read the arguments of {stage.script}")
            continue

        # -- the arguments the pipeline gives
        given = set()
        for token in stage.args:
            if not token.startswith("--"):
                continue
            option, info = _resolve(token, options)
            if option is None:
                if dynamic:
                    continue
                reason = "ambiguous abbreviation" if info else "unknown argument"
                errors.append(f"{stage.name}: {reason} {token} (not defined in {stage.script})")
            else:
                given.add(option)
                if info:
                    notes.append(f"{stage.name}: {token} is an abbreviation of {option}")

        # -- required arguments that are missing
        for flag, info in options.items():
            if flag.startswith("--") and info["required"] and flag not in given:
                errors.append(f"{stage.name}: required argument {flag} is not given")

        # -- path defaults the script would silently fall back to
        shown = set()
        for flag, info in sorted(options.items()):
            default = info["default"]
            if (not flag.startswith("--") or flag in given or id(info) in shown
                    or not isinstance(default, str) or any(c.isspace() for c in default)
                    or not ("/" in default or default.lower().endswith(PATH_SUFFIXES))):
                continue
            dest = info["dest"] or flag.lstrip("-").replace("-", "_")
            if dest not in used:
                continue                        # the script never reads it
            shown.add(id(info))
            help_text = info["help"] if isinstance(info["help"], str) else ""
            fallbacks.append((stage.name, flag, default, (Path(root) / default).exists(), " ".join(help_text.split())))
    return StageReport(len(scripts_found), errors, warnings, notes, fallbacks)
