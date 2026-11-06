"""Tests of deepsynth/utils/output.py: the progress bars of the trainings."""

import io
import os

import pytest

from deepsynth.utils import output


def _draw(monkeypatch: pytest.MonkeyPatch, columns: int | None) -> list[str]:
    """Draw a bar with a long postfix, on a terminal of the given width, and return each drawn line.

    Args:
        monkeypatch (pytest.MonkeyPatch): Replaces the terminal and its size (pytest fixture).
        columns (int | None): The width of the terminal; None: there is no terminal.

    Returns:
        list[str]: Every line the bar drew (each redraw starts with a carriage return).
    """
    def size(fd: int) -> os.terminal_size:
        if columns is None:
            raise OSError("not a terminal")
        return os.terminal_size((columns, 24))

    screen = io.StringIO()
    monkeypatch.setattr(output, "terminal", screen)
    monkeypatch.setattr(output.os, "get_terminal_size", size)
    bar = output.progress_bar(range(40))
    for _ in bar:
        bar.set_postfix_str("beta=0.0481 KLD=0.533 train=1.915 val=1.439")
    bar.close()
    return [line for line in screen.getvalue().replace("\n", "\r").split("\r") if line.strip()]


@pytest.mark.parametrize("columns", [60, 100, 200])
def test_the_bar_is_narrower_than_the_terminal(monkeypatch: pytest.MonkeyPatch, columns: int) -> None:
    """No drawn line reaches the edge of the terminal, so no redraw spills onto a new line.

    Args:
        monkeypatch (pytest.MonkeyPatch): pytest fixture.
        columns (int): The width of the terminal.
    """
    lines = _draw(monkeypatch, columns)
    assert lines and max(len(line.rstrip()) for line in lines) <= columns - 2


def test_the_bar_reaches_the_end(monkeypatch: pytest.MonkeyPatch) -> None:
    """The last line shows the whole loop done.

    Args:
        monkeypatch (pytest.MonkeyPatch): pytest fixture.
    """
    assert "40/40" in _draw(monkeypatch, 100)[-1]


def test_without_a_terminal_the_bar_still_works(monkeypatch: pytest.MonkeyPatch) -> None:
    """With no terminal (output redirected), the bar is drawn without a fixed width.

    Args:
        monkeypatch (pytest.MonkeyPatch): pytest fixture.
    """
    assert "40/40" in _draw(monkeypatch, None)[-1]
