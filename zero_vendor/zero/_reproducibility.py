"""Adapted from libzero 0.0.8 (Yura52/zero): improve_reproducibility()."""

import secrets
from typing import Optional

import torch

from . import random as _zero_random


def improve_reproducibility(
    base_seed: Optional[int], one_cuda_seed: bool = False
) -> int:
    """Set seeds in `random`, `numpy` and `torch` and make some cuDNN operations deterministic."""
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if base_seed is None:
        base_seed = secrets.randbits(128) % (2**32 - 1024)
    else:
        assert base_seed < (2**32 - 1024)
    _zero_random.seed(base_seed, one_cuda_seed)
    return base_seed
