"""scripts/pipeline/preflight.py

Checks run before any stage, so a mistake fails in seconds instead of after
hours of training. Only the first rows of each input file are read (names row
and type row): no patient data is loaded or printed.

Returns two lists, (errors, warnings). Errors stop the run.
"""

import csv
import os

VALID_TYPES = {"cat", "ord", "continue", "heure"}   # type labels of the input format
HEADER_SCAN_ROWS = 20                               # rows searched for the names row
SAMPLE_BYTES = 200_000                              # bytes read to guess the encoding


def _encoding(path):
    with open(path, "rb") as f:
        head = f.read(SAMPLE_BYTES)
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            head[:-4].decode(enc)       # the last bytes may cut a multi-byte character
            return enc
        except UnicodeDecodeError:
            continue
    return "latin-1"


def read_header(path):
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


def _typed(names, types):
    return {n: t for n, t in zip(names, types) if t in VALID_TYPES}


def _check_conditioning(cfg, typed_columns, errors, warnings):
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


def _check_single(cfg, errors, warnings):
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
    _check_conditioning(cfg, typed, errors, warnings)


def _check_tables(cfg, errors, warnings):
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
        for col, kind in typed.items():
            typed_columns.setdefault(col, kind)
    if used_tables == 0:
        errors.append(f"input.dir: no usable table in {folder} (typed columns and a '{pid}' column)")
        return
    _check_conditioning(cfg, typed_columns, errors, warnings)


def preflight(cfg):
    """Check the input files against the config. Returns (errors, warnings)."""
    errors, warnings = [], []
    if cfg.input.mode == "single":
        _check_single(cfg, errors, warnings)
    else:
        _check_tables(cfg, errors, warnings)
    return errors, warnings
