"""deepsynth/utils/process.py

Run a function in a fresh Python process.

Why: some code changes the state of the whole Python process. Importing tab_ddpm_lib sets
torch to 1 thread (the number of threads changes the order of floating-point sums), the
diffusion training sets the cuDNN flags, and each step seeds the global random generators its
own way. If two steps shared a process, the second would inherit that state and its results
would change. A fresh process per step keeps every step exactly as it was when each step was
its own script. The two VAE decoders called inside deepsynth/fusion/decode.py run the same way.
"""

import multiprocessing
import os
from typing import Any, Callable


def _run(fn: Callable, args: tuple, kwargs: dict, log_path: str | None) -> None:
    """In the new process: send all output to the log file (if any), then call the function.

    Args:
        fn (Callable): The function to call.
        args (tuple): Its positional arguments.
        kwargs (dict): Its keyword arguments.
        log_path (str | None): File that receives all the output; None keeps the caller's output.
    """
    if log_path is not None:
        fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND)
        os.dup2(fd, 1)
        os.dup2(fd, 2)
        os.close(fd)
    fn(*args, **kwargs)


def run_in_fresh_process(fn: Callable, *args: Any, log_path: str | None = None, **kwargs: Any) -> None:
    """Call fn(*args, **kwargs) in a new Python process and wait for it.

    Args:
        fn (Callable): A module-level function (the new process imports it by name).
        *args (Any): Its positional arguments (picklable: cfg and experiment are).
        log_path (str | None): File that receives all the output of the process; None keeps the caller's output.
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
