"""deepsynth/utils/output.py

Where a step writes. print() goes to both the terminal and the step's log; two exceptions:

    print(..., file=output.log)          the log only: the epoch-by-epoch lines of the trainings
    output.progress_bar(...)             the terminal only: the progress bars (tqdm)

run_in_fresh_process (deepsynth/utils/process.py) points log and terminal to the step's log and
to the terminal. When a step runs alone (python -m ...), they stay None: print() then writes to
sys.stdout and tqdm to sys.stderr, both the terminal.
"""

import os
from typing import Iterable, TextIO

from tqdm import tqdm

log: TextIO | None = None
terminal: TextIO | None = None


def progress_bar(iterable: Iterable | None = None, total: int | None = None) -> tqdm:
    """A progress bar on the terminal only, 2 characters narrower than the terminal.

    A bar exactly as wide as the terminal spills onto a new line in some terminals (such as
    VS Code's), and every redraw then leaves a new line behind.

    Args:
        iterable (Iterable | None): What the loop goes through, e.g. range(epochs).
        total (int | None): The number of updates, for a bar moved with bar.update(1).

    Returns:
        tqdm: The bar (close it with bar.close() after the loop).
    """
    try:
        width = os.get_terminal_size(2).columns - 2      # file descriptor 2 is the terminal of a step
    except OSError:
        width = None                                      # no terminal (output redirected): tqdm decides
    return tqdm(iterable, total=total, desc="Training", file=terminal, ncols=width)
