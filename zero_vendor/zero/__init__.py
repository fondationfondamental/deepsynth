"""Minimal drop-in replacement for Yura52's `zero` (packaged as `libzero` on PyPI).

libzero pins `torch<2`, which has no wheels for modern Python, so it can't be
installed here. TabDDPM's lib/util.py only uses two things from `zero`:

    - zero.Timer          (subclassed in util.py's Timer class)
    - zero.hardware.get_gpus_info()

This module reimplements just those two, copied/adapted from libzero 0.0.8
source (https://github.com/Yura52/zero), so it's a behavior-compatible stand-in.
"""

from . import hardware  # noqa
from . import random  # noqa
from ._timer import Timer  # noqa
from ._reproducibility import improve_reproducibility  # noqa
