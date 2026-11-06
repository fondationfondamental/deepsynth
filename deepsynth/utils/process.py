"""deepsynth/utils/process.py

Run a function in a fresh Python process.

Why: some code changes the state of the whole Python process. Importing tab_ddpm_lib sets
torch to 1 thread (the number of threads changes the order of floating-point sums), the
diffusion training sets the cuDNN flags, and each step seeds the global random generators its
own way. If two steps shared a process, the second would inherit that state and its results
would change. A fresh process per step keeps every step exactly as it was when each step was
its own script. The two VAE decoders called inside deepsynth/fusion/decode.py run the same way.

Output: with a log file, the process writes print() to both the terminal and the log, the
epoch-by-epoch lines to the log only, and the progress bars to the terminal only (see
deepsynth/utils/output.py). The processes it starts in turn (the decoders) write the same way.
"""

import io
import multiprocessing
import os
import sys
from typing import Any, Callable, TextIO

from deepsynth.utils import output

SPLIT_OUTPUT = "DEEPSYNTH_SPLIT_OUTPUT"   # set in a step's process; inherited by the processes it starts


class _Both(io.TextIOBase):
    """A text stream that writes everything to two others: the log and the terminal."""

    def __init__(self, log: TextIO, terminal: TextIO) -> None:
        """Keep the two streams.

        Args:
            log (TextIO): The log file.
            terminal (TextIO): The terminal.
        """
        self.log = log
        self.terminal = terminal

    def write(self, text: str) -> int:
        """Write text to both streams.

        Args:
            text (str): The text.

        Returns:
            int: Its length.
        """
        self.log.write(text)
        self.terminal.write(text)
        return len(text)

    def flush(self) -> None:
        """Flush both streams."""
        self.log.flush()
        self.terminal.flush()

    def writable(self) -> bool:
        """The stream can be written to.

        Returns:
            bool: True.
        """
        return True

    def fileno(self) -> int:
        """The file descriptor of the log (for code that writes to it directly).

        Returns:
            int: 1, the log.
        """
        return self.log.fileno()

    @property
    def encoding(self) -> str:
        """The encoding of both streams."""
        return "utf-8"


def _split_output() -> None:
    """In a step's process: print() to both the log (fd 1) and the terminal (fd 2), and set output.log / output.terminal."""
    log = open(1, "w", encoding="utf-8", errors="replace", buffering=1, closefd=False)
    terminal = open(2, "w", encoding="utf-8", errors="replace", buffering=1, closefd=False)
    output.log, output.terminal = log, terminal
    sys.stdout = sys.stderr = _Both(log, terminal)


def _run(fn: Callable, args: tuple, kwargs: dict, log_path: str | None) -> None:
    """In the new process: set up the output, then call the function.

    Args:
        fn (Callable): The function to call.
        args (tuple): Its positional arguments.
        kwargs (dict): Its keyword arguments.
        log_path (str | None): The log file of the step; None keeps the caller's output.
    """
    if log_path is not None:
        fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND)
        os.dup2(fd, 1)              # file descriptor 1 becomes the log, 2 stays the terminal
        os.close(fd)
        os.environ[SPLIT_OUTPUT] = "1"
    if os.environ.get(SPLIT_OUTPUT):
        _split_output()
    fn(*args, **kwargs)


def run_in_fresh_process(fn: Callable, *args: Any, log_path: str | None = None, **kwargs: Any) -> None:
    """Call fn(*args, **kwargs) in a new Python process and wait for it.

    Args:
        fn (Callable): A module-level function (the new process imports it by name).
        *args (Any): Its positional arguments (picklable: cfg and experiment are).
        log_path (str | None): The log file of the step (see the module docstring); None keeps the
            caller's output.
        **kwargs (Any): Its keyword arguments.

    Raises:
        SystemExit: If the function fails (its traceback is in its output), which stops the pipeline.
    """
    os.environ["PYTHONUNBUFFERED"] = "1"     # the log is written as the step runs
    process = multiprocessing.get_context("spawn").Process(target=_run, args=(fn, args, kwargs, log_path))
    process.start()
    process.join()
    if process.exitcode != 0:
        where = f", see {log_path}" if log_path else ""
        raise SystemExit(f"{fn.__name__} failed (exit code {process.exitcode}){where}")
