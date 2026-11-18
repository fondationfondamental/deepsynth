"""The pipeline with a types file (input.types_file): the config key, the dry run, build_dataset and the
copy into the experiment folder.

The key test builds the same tiny dataset twice, once typed by row 2 of each CSV and once from raw CSVs
plus a types file: the processed dataset must be the same, byte for byte.
Every input file is a tiny CSV written for each test (no patient data).
"""

from pathlib import Path

import pytest
import yaml

from deepsynth.config import Config, load_config, save_config
from deepsynth.experiment import Experiment
from deepsynth.preprocessing.build_dataset import build_dataset
from deepsynth.preprocessing.check_input import check_input, describe_checks

ROOT = Path(__file__).parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "pipeline.config.yaml"
N = 40                                   # patients


# ---------------------------------------------------------------------------
# Fake input files
# ---------------------------------------------------------------------------


def _columns(i: int) -> dict[str, str]:
    """The variables of patient i: name -> value as text.

    Args:
        i (int): The patient number.

    Returns:
        dict[str, str]: Column -> value.
    """
    return {"sex": "f" if i % 2 else "m", "arm": "ab"[i % 3 % 2], "age": str(20 + (i * 7) % 50),
            "severity": str(i % 4), "wake": f"{6 + i % 3}:{(i * 5) % 60:02d}", "note": f"text {i}"}


TYPES = {"usubjid": "", "visitnum": "", "sex": "cat", "arm": "cat", "age": "continue",
         "severity": "ord", "wake": "heure", "note": ""}


def _write_csv(path: Path, header: list[str], rows: list[list[str]], type_row: bool) -> None:
    """Write an input CSV: names, then (if type_row) the types, then the rows.

    Args:
        path (Path): The file.
        header (list[str]): The column names.
        rows (list[list[str]]): The data rows.
        type_row (bool): Whether to write the row of types under the names.
    """
    lines = [header] + ([[TYPES[c] for c in header]] if type_row else []) + rows
    path.write_text("\n".join(",".join(r) for r in lines) + "\n")


def _single(folder: Path, type_row: bool) -> Path:
    """One CSV, one row per patient.

    Args:
        folder (Path): Where to write it.
        type_row (bool): Whether the CSV has a type row.

    Returns:
        Path: The CSV.
    """
    folder.mkdir(parents=True, exist_ok=True)
    header = ["usubjid", "sex", "arm", "age", "severity", "wake", "note"]
    rows = [[f"P{i}", *(_columns(i)[c] for c in header[1:])] for i in range(N)]
    _write_csv(folder / "patients.csv", header, rows, type_row)
    return folder / "patients.csv"


def _tables(folder: Path, type_row: bool) -> Path:
    """A folder of tables with two visits per patient and a visit table (visit 2 is kept).

    Args:
        folder (Path): The folder to write.
        type_row (bool): Whether the data tables have a type row (the visit table never has one).

    Returns:
        Path: The folder.
    """
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "visits.csv").write_text("usubjid,visitnum,id_visit\n"
                                       + "".join(f"P{i},V{v},{v}\n" for i in range(N) for v in (1, 2)))
    for name, cols in (("demography.csv", ["sex", "arm", "age"]), ("clinical.csv", ["severity", "wake", "note"])):
        rows = [[f"P{i}", f"V{v}", *(_columns(i + 100 * v)[c] for c in cols)] for i in range(N) for v in (1, 2)]
        _write_csv(folder / name, ["usubjid", "visitnum", *cols], rows, type_row)
    return folder


def _types_yaml(path: Path, text: str) -> Path:
    """Write a types file.

    Args:
        path (Path): The file.
        text (str): Its YAML text.

    Returns:
        Path: The file.
    """
    path.write_text(text, encoding="utf-8")
    return path


SINGLE_TYPES = '''"patients.csv":
  "usubjid": ignore
  "sex": cat
  "arm": cat
  "age": continue
  "severity": ord
  "wake": heure
  # "note": ignore
'''

TABLES_TYPES = '''"demography.csv":
  "usubjid": ignore
  "visitnum": ignore
  "sex": cat
  "arm": cat
  "age": continue
"clinical.csv":
  "usubjid": ignore
  "severity": ord
  "wake": heure
  "note": ignore
"visits.csv":
  "id_visit": cat
'''


def _config(*overrides: str) -> Config:
    """The fixture config with --set overrides.

    Args:
        *overrides (str): Each "section.key=value".

    Returns:
        Config: The validated config.
    """
    return load_config(str(FIXTURE), list(overrides))


def _build(root: Path, *overrides: str) -> tuple[bytes, bytes]:
    """Run build_dataset in a new experiment folder.

    Args:
        root (Path): The experiment folder to create.
        *overrides (str): --set overrides of the fixture config.

    Returns:
        tuple[bytes, bytes]: The bytes of processed/dataset.csv and processed/metadata.json.
    """
    experiment = Experiment(root)
    experiment.create()
    build_dataset(_config(*overrides), experiment)
    return Path(experiment.dataset_csv).read_bytes(), Path(experiment.metadata_json).read_bytes()


# ---------------------------------------------------------------------------
# The config key
# ---------------------------------------------------------------------------


def test_the_key_is_required(tmp_path: Path) -> None:
    """A config without input.types_file is refused, and the message says what to write."""
    raw = yaml.safe_load(FIXTURE.read_text())
    del raw["input"]["types_file"]
    path = tmp_path / "no_key.config.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(SystemExit, match="input.types_file: required .write 'types_file: null'"):
        load_config(str(path))                   # load_config exits with every problem of the config


@pytest.mark.parametrize("value, expected", [("types.yaml", "types.yaml"), ("null", None)])
def test_the_key_takes_a_path_or_null(value: str, expected: str | None) -> None:
    """A path or null are valid.

    Args:
        value (str): The --set value.
        expected (str | None): What the steps read.
    """
    assert _config(f"input.types_file={value}").input.types_file == expected


@pytest.mark.parametrize("value", ["123", "''", "[a, b]"])
def test_the_key_rejects_anything_else(value: str) -> None:
    """A number, an empty text or a list are refused.

    Args:
        value (str): The --set value.
    """
    with pytest.raises(SystemExit, match="input.types_file: expected the path of a types file, or null"):
        _config(f"input.types_file={value}")


# ---------------------------------------------------------------------------
# build_dataset: the same result with a types file
# ---------------------------------------------------------------------------


def test_single_csv_gives_the_same_dataset(tmp_path: Path) -> None:
    """Single CSV: row-2 types and types file give byte-identical dataset.csv and metadata.json."""
    typed = _single(tmp_path / "typed", type_row=True)
    raw = _single(tmp_path / "raw", type_row=False)
    types = _types_yaml(tmp_path / "types.yaml", SINGLE_TYPES)
    common = ("input.mode=single", "input.visit=null")
    before = _build(tmp_path / "exp_row2", *common, f"input.csv={typed}")
    after = _build(tmp_path / "exp_yaml", *common, f"input.csv={raw}", f"input.types_file={types}")
    assert after == before


def test_tables_give_the_same_dataset_and_skip_the_visit_table(tmp_path: Path) -> None:
    """Tables with a visit filter: byte-identical output. The types file lists the visit table with a
    typed column, and it is still not used as a data table."""
    typed = _tables(tmp_path / "typed", type_row=True)
    raw = _tables(tmp_path / "raw", type_row=False)
    types = _types_yaml(tmp_path / "types.yaml", TABLES_TYPES)
    before = _build(tmp_path / "exp_row2", f"input.dir={typed}")
    after = _build(tmp_path / "exp_yaml", f"input.dir={raw}", f"input.types_file={types}")
    assert after == before
    assert b"id_visit" not in after[0]


def test_a_table_left_out_of_the_types_file_is_skipped(tmp_path: Path) -> None:
    """A table that is not listed (or is ignore) is not read: its columns are not in the dataset."""
    raw = _tables(tmp_path / "raw", type_row=False)
    types = _types_yaml(tmp_path / "types.yaml", TABLES_TYPES.split('"clinical.csv"')[0] + '"clinical.csv": ignore\n')
    dataset, _ = _build(tmp_path / "exp", f"input.dir={raw}", f"input.types_file={types}")
    header = dataset.decode("utf-8-sig").splitlines()[0]
    assert header == "patient_id,age,sex,arm"


@pytest.mark.parametrize("types_text, message", [
    (SINGLE_TYPES + '  "agee": continue\n', "'agee' is in the types file but is not a column of the file"),
    ('"other.csv":\n  "age": continue\n', "'patients.csv' is not in the types file"),
    ('"patients.csv": ignore\n', "or is set to ignore"),
])
def test_build_dataset_errors(tmp_path: Path, types_text: str, message: str) -> None:
    """build_dataset run alone (no dry run) stops on a typo, or on a CSV the types file does not use.

    Args:
        tmp_path (Path): The test folder.
        types_text (str): The types file.
        message (str): Part of the expected error.
    """
    raw = _single(tmp_path / "raw", type_row=False)
    types = _types_yaml(tmp_path / "types.yaml", types_text)
    with pytest.raises(ValueError, match=message):
        _build(tmp_path / "exp", "input.mode=single", "input.visit=null", f"input.csv={raw}",
               f"input.types_file={types}")


def test_build_dataset_stops_on_a_leftover_type_row(tmp_path: Path) -> None:
    """With a types file, a CSV that still has its type row stops the step: the row would be a patient."""
    typed = _single(tmp_path / "typed", type_row=True)
    types = _types_yaml(tmp_path / "types.yaml", SINGLE_TYPES)
    with pytest.raises(ValueError, match="the row under the column names is a type row"):
        _build(tmp_path / "exp", "input.mode=single", "input.visit=null", f"input.csv={typed}",
               f"input.types_file={types}")


# ---------------------------------------------------------------------------
# The dry run
# ---------------------------------------------------------------------------


def _check(tmp_path: Path, types_text: str, *overrides: str) -> tuple[list[str], list[str], str]:
    """Run the input checks on raw tables with a types file.

    Args:
        tmp_path (Path): The test folder.
        types_text (str): The types file.
        *overrides (str): More --set overrides.

    Returns:
        tuple[list[str], list[str], str]: The errors, the warnings and the printed text.
    """
    folder = tmp_path / "raw" if (tmp_path / "raw").exists() else _tables(tmp_path / "raw", type_row=False)
    types = _types_yaml(tmp_path / "types.yaml", types_text)
    cfg = _config(f"input.dir={folder}", f"input.types_file={types}", *overrides)
    errors, warnings = check_input(cfg)
    return errors, warnings, describe_checks(cfg, errors, warnings)


def test_dry_run_ok_and_columns_used(tmp_path: Path) -> None:
    """A good types file: no problem, and one line per table says how many columns are used."""
    errors, warnings, text = _check(tmp_path, TABLES_TYPES)
    assert (errors, warnings) == ([], [])
    assert f"Types        : {tmp_path / 'types.yaml'}" in text
    assert "  clinical.csv  2 column(s) used, 3 not used (ignore or not listed)" in text
    assert "  demography.csv  3 column(s) used, 2 not used (ignore or not listed)" in text
    assert "visits.csv  " not in text                               # the visit table is not a data table


def test_dry_run_without_types_file_is_unchanged() -> None:
    """With types_file: null, the printed input has no Types line."""
    assert "Types" not in describe_checks(_config(), [], [])


@pytest.mark.parametrize("types_text, message", [
    (TABLES_TYPES.replace('"age": continue', '"agee": continue'),
     "demography.csv: 'agee' is in the types file but is not a column of the file (typo?)"),
    ('"demography.csv":\n  "age":\n', "input.types_file: "),
])
def test_dry_run_errors(tmp_path: Path, types_text: str, message: str) -> None:
    """A typo in a column name and an invalid types file are errors.

    Args:
        tmp_path (Path): The test folder.
        types_text (str): The types file.
        message (str): Part of the expected error.
    """
    errors, _, text = _check(tmp_path, types_text)
    assert any(message in e for e in errors)
    assert "ERROR  input" in text


def test_dry_run_leftover_type_row_is_an_error(tmp_path: Path) -> None:
    """Tables that still have their type row, with a types file: one error per table."""
    _tables(tmp_path / "raw", type_row=True)
    errors, _, _ = _check(tmp_path, TABLES_TYPES)
    assert sum("is a type row" in e for e in errors) == 2


def test_dry_run_warnings_for_files(tmp_path: Path) -> None:
    """A table missing from the types file is skipped (warning); a listed file that does not exist is a warning;
    a table set to ignore is skipped without a warning."""
    text = TABLES_TYPES.split('"clinical.csv"')[0] + '"labs.csv":\n  "x": cat\n'
    errors, warnings, _ = _check(tmp_path, text)
    assert errors == []
    assert warnings == ["labs.csv: in the types file but not in input.dir",
                        "clinical.csv: not in the types file, the table will be skipped"]
    errors, warnings, _ = _check(tmp_path, text.replace('"labs.csv":\n  "x": cat\n', '"clinical.csv": ignore\n'))
    assert (errors, warnings) == ([], [])


def test_dry_run_conditioning_column_left_out(tmp_path: Path) -> None:
    """A conditioning column set to ignore in the types file gets the existing error."""
    errors, _, _ = _check(tmp_path, TABLES_TYPES.replace('"arm": cat', '"arm": ignore'))
    assert any("conditioning.columns: 'arm' is not a typed column" in e for e in errors)


@pytest.mark.parametrize("types_text, message", [
    ('"other.csv":\n  "age": continue\n', "'patients.csv' is not in the types file"),
    ('"patients.csv": ignore\n', "or is set to ignore"),
    ('"patients.csv":\n  "usubjid": ignore\n  "sex": ignore\n', "no column of 'patients.csv' has a type"),
])
def test_dry_run_single_csv_errors(tmp_path: Path, types_text: str, message: str) -> None:
    """Single CSV: it must be in the types file, not ignored, and have a typed column.

    Args:
        tmp_path (Path): The test folder.
        types_text (str): The types file.
        message (str): Part of the expected error.
    """
    raw = _single(tmp_path / "raw", type_row=False)
    types = _types_yaml(tmp_path / "types.yaml", types_text)
    cfg = _config("input.mode=single", f"input.csv={raw}", f"input.types_file={types}")
    errors, _ = check_input(cfg)
    assert any(message in e for e in errors)


# ---------------------------------------------------------------------------
# The copy in the experiment folder
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("with_types", [True, False])
def test_the_types_file_is_copied_next_to_the_config(tmp_path: Path, with_types: bool) -> None:
    """save_config copies the types file as types.yaml; with types_file: null there is no copy.

    Args:
        tmp_path (Path): The test folder.
        with_types (bool): Whether the config has a types file.
    """
    types = _types_yaml(tmp_path / "my_types.yaml", TABLES_TYPES)
    cfg = _config(f"input.types_file={types if with_types else 'null'}")
    experiment = Experiment(tmp_path / "exp")
    experiment.create()
    save_config(cfg, experiment, [])
    copy = Path(experiment.types_yaml)
    assert copy.exists() is with_types
    if with_types:
        assert copy.read_text(encoding="utf-8") == TABLES_TYPES
