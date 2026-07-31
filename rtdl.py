"""Minimal stub for `rtdl` (Research on Tabular Deep Learning, Yura52/rtdl).

The real `rtdl` on PyPI pins `torch>=1.7,<2`, which has no wheels for modern
Python, so it can't be installed here.

TabDDPM's lib/deep.py only does:

    import rtdl
    ...
    isinstance(module, (..., rtdl.CLSToken, rtdl.NumericalFeatureTokenizer,
                         rtdl.CategoricalFeatureTokenizer, ...))

inside `default_zero_weight_decay_condition`, which decides whether a
module's params should be excluded from weight decay. TabDDPM's own diffusion
model code (tab_ddpm/modules.py) has its own vendored MLP/ResNet and never
actually constructs or uses these rtdl classes -- so for the diffusion
pipeline, these just need to exist as distinguishable types for isinstance()
to not error out. They're not meant to be instantiated/used as real layers.

If you end up training an FT-Transformer baseline (rather than the diffusion
model) and need the real tokenizer/CLS-token behavior, this stub is NOT
sufficient -- let me know and we can vendor the real implementations instead.
"""

import torch.nn as nn


class CLSToken(nn.Module):
    """Stub. Not the real implementation -- see module docstring."""

    pass


class NumericalFeatureTokenizer(nn.Module):
    """Stub. Not the real implementation -- see module docstring."""

    pass


class CategoricalFeatureTokenizer(nn.Module):
    """Stub. Not the real implementation -- see module docstring."""

    pass
