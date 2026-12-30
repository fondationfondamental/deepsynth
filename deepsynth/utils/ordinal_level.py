"""deepsynth/utils/ordinal_level.py

One number per patient for an ordinal column: the level the categorical VAE gives it, used where the decoded
columns are compared through correlations (the categorical VAE's correlation loss, deepsynth/vae_cat/model.py, and
the fusion, deepsynth/fusion/cross_attention.py). The value drawn for the output is not concerned.

The ordinal head gives, per patient, one raw score per level plus a last one for "missing"; it is trained and sampled
through the softmax of these scores (one probability per level). vae.categorical_training.ordinal_expected_level:

    sigmoid_sum  the sum of the sigmoids of all the scores, the missing one included (the behaviour before the
                 setting). A sum does not depend on the order of the scores, so it does not say which level is high:
                 a patient sure of level 0 and one sure of level 3 get the same number.
    softmax      the expected level: sum over the real levels of level x probability, the missing class left out and
                 the probabilities of the real levels rescaled to 1. A patient sure of level 2 gets about 2.

Example, 4 levels and the missing class, raw scores 7 for the sure level and 0 for the others (99.6 % sure):
    sure of level      0      1      2      3
    sigmoid_sum      3.00   3.00   3.00   3.00
    softmax          0.01   1.00   2.00   2.99
"""

import torch
import torch.nn.functional as F

from deepsynth.utils.training_config import ORDINAL_EXPECTED_LEVELS


def ordinal_level(logits: torch.Tensor, ordinal_expected_level: str) -> torch.Tensor:
    """The level of an ordinal column as one number per patient.

    Args:
        logits (torch.Tensor): The raw scores of the ordinal head, shape (B, levels + 1); the last column is the
            "missing" class.
        ordinal_expected_level (str): "sigmoid_sum" (as before the setting) or "softmax" (the expected level).

    Returns:
        torch.Tensor: Shape (B, 1). With softmax, between 0 and levels - 1 (0 if the column has a single level).

    Raises:
        ValueError: If ordinal_expected_level is unknown, or logits is not 2-D with at least one column.
    """
    if ordinal_expected_level not in ORDINAL_EXPECTED_LEVELS:
        raise ValueError(f"ordinal_expected_level: expected one of {ORDINAL_EXPECTED_LEVELS}, "
                         f"got {ordinal_expected_level!r}")
    if logits.dim() != 2 or logits.shape[1] < 1:
        raise ValueError(f"ordinal logits: expected shape (patients, levels + 1), got {tuple(logits.shape)}")
    if ordinal_expected_level == "sigmoid_sum":
        return torch.sigmoid(logits).sum(1, keepdim=True)          # the operations made before the setting
    n_levels = logits.shape[1] - 1                                 # the last score is the missing class
    if n_levels == 0:
        return logits.new_zeros((logits.shape[0], 1))
    # softmax over the real levels only = their probabilities rescaled to 1 without the missing class
    probabilities = F.softmax(logits[:, :n_levels], dim=1)
    levels = torch.arange(n_levels, dtype=logits.dtype, device=logits.device)
    return (probabilities * levels).sum(1, keepdim=True)
