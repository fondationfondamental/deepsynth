"""The checks of the input files and what the pipeline prints about them (deepsynth/preprocessing/check_input.py).

The input files are tiny CSVs written for each test: a names row, a type row, then the data.
"""

import importlib
import sys
from pathlib import Path

import pytest

from deepsynth.config import Config, load_config
from deepsynth.preprocessing.check_input import check_input, describe_checks
from deepsynth.utils.process import run_in_fresh_process

ROOT = Path(__file__).parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "pipeline.config.yaml"
VISITS = "usubjid,visitnum,id_visit\n,,\nP1,V1,2\nP2,V1,2\n"
DEMOGRAPHY = "usubjid,visitnum,sex,arm,age\n,,cat,cat,continue\nP1,V1,f,a,30\nP2,V1,m,b,40\n"


def _tables(folder: Path, **extra: str) -> Path:
    """Write a valid folder of tables (visits.csv, demography.csv) plus any extra table.

    Args:
        folder (Path): The folder to write in.
        **extra (str): More tables, file stem -> CSV text.

    Returns:
        Path: The folder.
    """
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "visits.csv").write_text(VISITS)
    (folder / "demography.csv").write_text(DEMOGRAPHY)
    for stem, text in extra.items():
        (folder / f"{stem}.csv").write_text(text)
    return folder


def _config(*overrides: str) -> Config:
    """The fixture config with --set overrides.

    Args:
        *overrides (str): Each "section.key=value".

    Returns:
        Config: The validated config.
    """
    return load_config(str(FIXTURE), list(overrides))


def test_valid_tables_print_ok(tmp_path: Path) -> None:
    """Valid tables: no error, no warning, two OK lines and the input described."""
    cfg = _config(f"input.dir={_tables(tmp_path)}")
    errors, warnings = check_input(cfg)
    text = describe_checks(cfg, errors, warnings)
    assert (errors, warnings) == ([], [])
    assert f"folder of tables  {tmp_path}  (visit kept: id_visit == 2, listed in visits.csv)" in text
    assert "Conditioning : sex, arm" in text
    assert "  OK     config      every key is present and valid" in text
    assert "  OK     input       files match the config (0 warnings)" in text
    assert "ERROR" not in text


def test_warnings_are_listed_under_ok(tmp_path: Path) -> None:
    """A table without typed columns is a warning: the input is still OK and the warning is listed."""
    folder = _tables(tmp_path, notes="usubjid,comment\n,\nP1,x\n")
    cfg = _config(f"input.dir={folder}")
    errors, warnings = check_input(cfg)
    text = describe_checks(cfg, errors, warnings)
    assert errors == [] and len(warnings) == 1
    assert "  OK     input       files match the config (1 warning)" in text
    assert "           - warning: notes.csv: no typed column, the table will be skipped" in text


def test_errors_print_error_and_every_problem(tmp_path: Path) -> None:
    """A missing input folder is an error: an ERROR line with the problem, no OK line for the input."""
    cfg = _config(f"input.dir={tmp_path / 'missing'}")
    errors, warnings = check_input(cfg)
    text = describe_checks(cfg, errors, warnings)
    assert len(errors) == 1
    assert "  ERROR  input       1 problem:" in text
    assert f"           - input.dir: folder not found: {tmp_path / 'missing'}" in text
    assert "OK     input" not in text


def test_conditioning_errors_are_counted(tmp_path: Path) -> None:
    """Two untyped conditioning columns: two problems, both listed."""
    cfg = _config(f"input.dir={_tables(tmp_path)}", "conditioning.columns=[age, site]")
    errors, warnings = check_input(cfg)
    text = describe_checks(cfg, errors, warnings)
    assert "  ERROR  input       2 problems:" in text
    assert "'age' is typed 'continue'" in text and "'site' is not a typed column" in text


@pytest.mark.parametrize("overrides, source", [
    (["input.visit=null"], "(no visit filter)"),
    (["input.mode=single"], "single CSV  data/fake/merged.csv"),
])
def test_the_input_line_follows_the_mode(overrides: list[str], source: str) -> None:
    """The Input line says where the data comes from, for each input mode.

    Args:
        overrides (list[str]): --set overrides of the fixture config.
        source (str): Expected part of the Input line.
    """
    text = describe_checks(_config(*overrides), [], [])
    assert source in text.splitlines()[0]


def _dry_run(argv: list[str]) -> None:
    """In a fresh process: run `python run_pipeline.py <argv> --dry-run` from the repository root.

    Args:
        argv (list[str]): The command-line arguments.
    """
    sys.path.insert(0, str(ROOT))
    sys.argv = ["run_pipeline.py", *argv, "--dry-run"]
    importlib.import_module("run_pipeline").main()


def test_dry_run_prints_the_checks_then_the_steps(tmp_path: Path) -> None:
    """The dry run prints the verification, then the steps, and creates nothing."""
    log = tmp_path / "dry_run.log"
    before = sorted((ROOT / "experiments").glob("*")) if (ROOT / "experiments").exists() else []
    run_in_fresh_process(_dry_run, ["--config", str(FIXTURE), "--set", f"input.dir={_tables(tmp_path / 't')}"],
                         log_path=str(log))
    text = log.read_text()
    assert "(not created)" in text
    assert text.index("OK     input") < text.index("  build_dataset ") < text.index("  write_report ")
    assert "Dry run: nothing was executed, no folder was created." in text
    after = sorted((ROOT / "experiments").glob("*")) if (ROOT / "experiments").exists() else []
    assert after == before


def test_dry_run_stops_on_failed_checks(tmp_path: Path) -> None:
    """Failed checks: the dry run prints the ERROR line and stops before listing the steps."""
    log = tmp_path / "dry_run.log"
    with pytest.raises(SystemExit, match="exit code 2"):
        run_in_fresh_process(_dry_run, ["--config", str(FIXTURE), "--set", f"input.dir={tmp_path / 'missing'}"],
                             log_path=str(log))
    text = log.read_text()
    assert "ERROR  input       1 problem:" in text
    assert "The checks above FAILED" in text
    assert "build_dataset" not in text
