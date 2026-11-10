"""Moving the type row of CSV files into the types file (deepsynth/preprocessing/type_row_to_yaml.py).

The key test: the processed dataset built from the original CSVs (types in row 2) and from the
duplicates plus the updated types file are the same, byte for byte (reproducibility of past results).
Every input file is a tiny CSV written for each test (no patient data).
"""

from pathlib import Path

import pytest

from deepsynth.config import load_config
from deepsynth.experiment import Experiment
from deepsynth.preprocessing.build_dataset import build_dataset
from deepsynth.preprocessing.data_types_file import read_types_file
from deepsynth.preprocessing.type_row_to_yaml import main

ROOT = Path(__file__).parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "pipeline.config.yaml"
N = 40


def _lines(rows: list[list[str]], sep: str = ",") -> str:
    """CSV text from rows.

    Args:
        rows (list[list[str]]): The rows.
        sep (str): The separator.

    Returns:
        str: The text, one line per row.
    """
    return "".join(sep.join(r) + "\n" for r in rows)


def _demography(folder: Path, sep: str = ",", encoding: str = "utf-8") -> Path:
    """A CSV with a type row: the id and 'note' have an empty cell, 'severity' is ord in row 2.

    Args:
        folder (Path): Where to write it.
        sep (str): The separator.
        encoding (str): The encoding.

    Returns:
        Path: The CSV.
    """
    folder.mkdir(parents=True, exist_ok=True)
    rows = [["usubjid", "sex", "âge", "severity", "note"], ["", "cat", "continue", "ord", ""]]
    rows += [[f"P{i}", "f" if i % 2 else "m", str(20 + i), str(i % 3), f'"a, {i}"'] for i in range(N)]
    path = folder / "demography.csv"
    path.write_bytes(_lines(rows, sep).encode(encoding))
    return path


# What infer_data_types detected: severity as cat (row 2 says ord, and row 2 wins), note as cat.
DETECTED = '''# a comment of the tool
"demography.csv":
  "usubjid": ignore    # patient id
  "sex": cat
  "âge": continue
  "severity": cat      # detected cat, row 2 says ord
  "note": cat
"visits.csv": ignore
'''


def _types(folder: Path, text: str = DETECTED) -> Path:
    """Write the types file the tool would have written.

    Args:
        folder (Path): Where to write it.
        text (str): Its text.

    Returns:
        Path: The file.
    """
    path = folder / "types.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_row_2_wins_and_empty_cells_are_commented_out(tmp_path: Path) -> None:
    """Typed columns get the row-2 type; empty cells become commented lines with the detected type."""
    _demography(tmp_path)
    types = _types(tmp_path)
    main([str(tmp_path), "--types", str(types)])
    text = types.read_text(encoding="utf-8")
    assert read_types_file(str(types)) == {
        "demography_duplicate.csv": {"sex": "cat", "âge": "continue", "severity": "ord"},
        "visits.csv": None,
    }
    assert '  # "usubjid": ignore' in text and '  # "note": cat' in text
    assert '"demography.csv"' not in text                      # the original is replaced by its copy


@pytest.mark.parametrize("sep, encoding", [(",", "utf-8"), (";", "cp1252"), ("\t", "utf-8-sig")])
def test_the_duplicate_is_the_original_without_row_2(tmp_path: Path, sep: str, encoding: str) -> None:
    """The copy is the original minus the type row, byte for byte; the original is not changed.

    Args:
        tmp_path (Path): The test folder.
        sep (str): The separator.
        encoding (str): The encoding (utf-8-sig writes a BOM, which must be kept).
    """
    original = _demography(tmp_path, sep, encoding)
    before = original.read_bytes()
    main([str(original), "--types", str(_types(tmp_path))])
    lines = before.splitlines(keepends=True)
    assert (tmp_path / "demography_duplicate.csv").read_bytes() == lines[0] + b"".join(lines[2:])
    assert original.read_bytes() == before


def test_the_other_entries_keep_their_text(tmp_path: Path) -> None:
    """Only the entry of the moved CSV changes: the other entries and the comments stay as written."""
    _demography(tmp_path)
    types = _types(tmp_path, DETECTED.replace('"visits.csv": ignore', '"visits.csv": ignore   # --ignore-file\n'
                                                                    '# "labs.csv":\n#   "x": cat'))
    main([str(tmp_path), "--types", str(types)])
    text = types.read_text(encoding="utf-8")
    assert text.startswith("# a comment of the tool\n")
    assert '"visits.csv": ignore   # --ignore-file\n# "labs.csv":\n#   "x": cat' in text


def test_a_csv_without_type_row_is_left_as_it_is(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """A visit table has no type row: no copy, its entry is kept, and the user is told."""
    _demography(tmp_path)
    (tmp_path / "visits.csv").write_text("usubjid,visitnum,id_visit\nP1,V1,2\n")
    main([str(tmp_path), "--types", str(_types(tmp_path))])
    assert not (tmp_path / "visits_duplicate.csv").exists()
    assert read_types_file(str(tmp_path / "types.yaml"))["visits.csv"] is None
    assert "visits.csv: no type row, left as it is" in capsys.readouterr().out


def test_a_wrong_label_stops_everything(tmp_path: Path) -> None:
    """A typo in a type row: the script stops, names the cell, and writes nothing."""
    path = _demography(tmp_path)
    path.write_text(path.read_text().replace(",continue,", ",continu,", 1))
    types = _types(tmp_path)
    with pytest.raises(SystemExit, match="'âge': 'continu'"):
        main([str(tmp_path), "--types", str(types)])
    assert types.read_text(encoding="utf-8") == DETECTED
    assert not (tmp_path / "demography_duplicate.csv").exists()


@pytest.mark.parametrize("what", ["types", "csv"])
def test_missing_inputs_are_errors(tmp_path: Path, what: str) -> None:
    """A missing types file or input path: an error, nothing written.

    Args:
        tmp_path (Path): The test folder.
        what (str): Which input is missing.
    """
    csv_path = _demography(tmp_path) if what == "types" else tmp_path / "missing.csv"
    types = tmp_path / "missing.yaml" if what == "types" else _types(tmp_path)
    with pytest.raises(SystemExit, match="error:"):
        main([str(csv_path), "--types", str(types)])


def test_running_it_twice_changes_nothing(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """A second run leaves an already moved CSV as it is: the commented-out detected types are kept,
    and the duplicates are not read as inputs."""
    _demography(tmp_path)
    types = _types(tmp_path)
    main([str(tmp_path), "--types", str(types)])
    first = types.read_text(encoding="utf-8")
    main([str(tmp_path), "--types", str(types)])
    assert types.read_text(encoding="utf-8") == first
    assert '  # "note": cat' in first
    assert not (tmp_path / "demography_duplicate_duplicate.csv").exists()
    assert "demography.csv: already moved to demography_duplicate.csv" in capsys.readouterr().out


def _build(root: Path, *overrides: str) -> bytes:
    """build_dataset in a new experiment folder.

    Args:
        root (Path): The experiment folder.
        *overrides (str): --set overrides of the fixture config.

    Returns:
        bytes: processed/dataset.csv followed by processed/metadata.json.
    """
    experiment = Experiment(root)
    experiment.create()
    build_dataset(load_config(str(FIXTURE), list(overrides)), experiment)
    return Path(experiment.dataset_csv).read_bytes() + Path(experiment.metadata_json).read_bytes()


def test_past_results_are_reproduced_single_csv(tmp_path: Path) -> None:
    """Single CSV: original with row 2 vs duplicate + updated types file: the same processed dataset."""
    data = tmp_path / "data"
    original = _demography(data)
    types = _types(tmp_path)
    main([str(original), "--types", str(types)])
    common = ("input.mode=single", "input.visit=null", "conditioning.columns=[sex]")
    before = _build(tmp_path / "exp_row2", *common, f"input.csv={original}")
    after = _build(tmp_path / "exp_yaml", *common, f"input.csv={data / 'demography_duplicate.csv'}",
                   f"input.types_file={types}")
    assert after == before


def test_past_results_are_reproduced_tables(tmp_path: Path) -> None:
    """Tables with a visit table, the duplicates next to the originals: the same processed dataset."""
    data = tmp_path / "tables"
    data.mkdir()
    (data / "visits.csv").write_text("usubjid,visitnum,id_visit\n" + "".join(
        f"P{i},V{v},{v}\n" for i in range(N) for v in (1, 2)))
    (data / "demography.csv").write_text(_lines(
        [["usubjid", "visitnum", "sex", "arm", "age"], ["", "", "cat", "cat", "continue"]]
        + [[f"P{i}", f"V{v}", "f" if i % 2 else "m", "ab"[(i + v) % 2], str(20 + i + v)] for i in range(N) for v in (1, 2)]))
    (data / "clinical.csv").write_text(_lines(
        [["usubjid", "visitnum", "severity", "note"], ["", "", "ord", ""]]
        + [[f"P{i}", f"V{v}", str((i + v) % 4), f"t{i}"] for i in range(N) for v in (1, 2)]))
    types = _types(tmp_path, '"demography.csv":\n  "sex": cat\n  "arm": cat\n  "age": continue\n'
                             '"clinical.csv":\n  "severity": cat\n  "note": cat\n"visits.csv": ignore\n')
    before = _build(tmp_path / "exp_row2", f"input.dir={data}")
    main([str(data), "--types", str(types)])
    after = _build(tmp_path / "exp_yaml", f"input.dir={data}", f"input.types_file={types}")
    assert after == before
