"""Tests of deepsynth/utils/process.py: a function run in a fresh Python process."""

import os
from pathlib import Path

import pytest

from deepsynth.utils.process import run_in_fresh_process

STATE = {"value": "set at import"}   # changed by the parent below: a fresh process must not see the change


def _write(path: str, text: str) -> None:
    """Write text to a file (runs in the fresh process).

    Args:
        path (str): The file to write.
        text (str): Its content.
    """
    Path(path).write_text(text)


def _write_state(path: str) -> None:
    """Write the module state as seen by the fresh process.

    Args:
        path (str): The file to write.
    """
    Path(path).write_text(STATE["value"])


def _print_both_ways() -> None:
    """Write through print() and directly to file descriptor 1 (runs in the fresh process)."""
    print("from print")
    os.write(1, b"from the file descriptor\n")


def _fail() -> None:
    """Raise an error (runs in the fresh process).

    Raises:
        ValueError: Always.
    """
    raise ValueError("boom")


# ---- normal cases


def test_the_function_runs_with_its_arguments(tmp_path: Path) -> None:
    """Positional and keyword arguments reach the function.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    out = tmp_path / "out.txt"
    run_in_fresh_process(_write, str(out), text="hello")
    assert out.read_text() == "hello"


def test_runs_in_a_fresh_process_that_inherits_no_state(tmp_path: Path) -> None:
    """A change made in the parent process is not seen by the fresh process.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    out = tmp_path / "state.txt"
    STATE["value"] = "changed in the parent"
    try:
        run_in_fresh_process(_write_state, str(out))
    finally:
        STATE["value"] = "set at import"
    assert out.read_text() == "set at import"


def test_all_output_goes_to_the_log(tmp_path: Path) -> None:
    """Both Python output and output written to the file descriptor reach the log.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    log = tmp_path / "step.log"
    run_in_fresh_process(_print_both_ways, log_path=str(log))
    text = log.read_text()
    assert "from print" in text and "from the file descriptor" in text


# ---- invalid cases


def test_a_failure_stops_with_its_traceback_in_the_log(tmp_path: Path) -> None:
    """An error in the function stops the caller (SystemExit), and its traceback is in the log.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    log = tmp_path / "step.log"
    with pytest.raises(SystemExit, match="_fail failed"):
        run_in_fresh_process(_fail, log_path=str(log))
    assert "ValueError: boom" in log.read_text()


def test_wrong_arguments_stop_the_caller() -> None:
    """Calling the function with wrong arguments is reported as a failure."""
    with pytest.raises(SystemExit, match="_write failed"):
        run_in_fresh_process(_write, "only-one-argument")
