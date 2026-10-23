"""Tests of deepsynth/utils/process.py: a function run in a fresh Python process."""

import os
from pathlib import Path
from typing import Callable

import pytest

from deepsynth.utils import output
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


def _print_to_each_place() -> None:
    """Write one line to each place: both (print), the log only, the terminal only, and a tqdm bar."""
    print("to both")
    print("to the log only", file=output.log)
    print("to the terminal only", file=output.terminal)
    for _ in output.progress_bar(range(3)):
        pass


def _start_a_nested_process() -> None:
    """Start another fresh process without a log (as fusion/decode.py starts the decoders)."""
    run_in_fresh_process(_print_to_each_place)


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


@pytest.mark.parametrize("fn", [_print_to_each_place, _start_a_nested_process])
def test_each_line_goes_to_its_place(fn: Callable[[], None], tmp_path: Path,
                                     capfd: pytest.CaptureFixture[str]) -> None:
    """print() reaches the log and the terminal; output.log only the log; output.terminal and the bar
    only the terminal. A process started inside the step (without a log) writes the same way.

    Args:
        fn (Callable[[], None]): The function run as the step.
        tmp_path (Path): Temporary folder (pytest fixture).
        capfd (pytest.CaptureFixture[str]): The terminal of the processes (pytest fixture).
    """
    log = tmp_path / "step.log"
    run_in_fresh_process(fn, log_path=str(log))
    text, terminal = log.read_text(), capfd.readouterr().err
    assert "to both" in text and "to both" in terminal
    assert "to the log only" in text and "to the log only" not in terminal
    assert "to the terminal only" in terminal and "to the terminal only" not in text
    assert "3/3" in terminal and "3/3" not in text


def test_without_a_fresh_process_both_places_are_the_terminal() -> None:
    """A step run alone (python -m ...) writes everything to the terminal: output.log and output.terminal are None."""
    assert output.log is None and output.terminal is None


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


def test_a_failure_shows_its_traceback_on_the_terminal_too(tmp_path: Path,
                                                           capfd: pytest.CaptureFixture[str]) -> None:
    """The traceback of an error reaches the terminal as well as the log.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
        capfd (pytest.CaptureFixture[str]): The terminal of the processes (pytest fixture).
    """
    with pytest.raises(SystemExit):
        run_in_fresh_process(_fail, log_path=str(tmp_path / "step.log"))
    assert "ValueError: boom" in capfd.readouterr().err


def test_wrong_arguments_stop_the_caller() -> None:
    """Calling the function with wrong arguments is reported as a failure."""
    with pytest.raises(SystemExit, match="_write failed"):
        run_in_fresh_process(_write, "only-one-argument")
