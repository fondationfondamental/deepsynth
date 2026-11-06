"""Seed the random generators a script uses, so its random draws repeat from one run to the next."""

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed NumPy and PyTorch (CPU and every GPU). Call it once, before the first random draw."""
    np.random.seed(seed)
    torch.manual_seed(seed)
