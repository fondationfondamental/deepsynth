"""The final beta of a VAE training is returned by train_vae, not read back from the printed text.

The value the pipeline records (recorded_beta) must equal the beta printed in the last epoch
line, rounded to 5 decimals: it decides which runs are valid (beta_ok) and is written to the
metrics CSVs. Checked for both VAEs, with a full training and with an early stop.
"""

import contextlib
import io
import re
from pathlib import Path

import numpy as np
import pytest
import torch

from deepsynth.utils.vae_runs import recorded_beta
from deepsynth.vae_cat.model import train_vae as train_categorical
from deepsynth.vae_continue.model import train_vae as train_continuous

COMMON = dict(batch_size=32, epochs=8, z_dim=4, val_ratio=0.2, beta_init=0.01, beta_min=0.01, beta_max=0.5,
              target_kld=1.0, Kp=0.01, Ki=0.001, hidden_dim=16, corr_ssim_weight=0.0, weight_decay=0.0,
              grad_clip=1.0, mask_weight=0.1, ssim_mask_threshold=0.5, ssim_alpha=0.5, ssim_min_batch=8,
              device="cpu", patience=1)
RNG = np.random.default_rng(0)
X_CAT, X_ORD = RNG.integers(0, 3, (200, 3)), RNG.integers(0, 4, (200, 2))
X_NUM = RNG.normal(size=(200, 4)).astype(np.float32)


def _train(vae: str, learning_rate: float, out_prefix: str) -> tuple[float, str]:
    """Train one tiny VAE and return its final beta and everything it printed.

    Args:
        vae (str): "categorical" or "continuous".
        learning_rate (float): A large one makes the training stop early.
        out_prefix (str): Where train_vae saves its best checkpoint.

    Returns:
        tuple[float, str]: The beta returned by train_vae, and the printed text.
    """
    torch.manual_seed(0)
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        if vae == "categorical":
            _, beta = train_categorical(X_CAT, X_ORD, [3] * 3, [4] * 2, out_prefix=out_prefix, emb_dim=4,
                                        beta_error_sign="target_minus_kld",
                                        learning_rate=learning_rate, **COMMON)
        else:
            _, _, _, beta, *_ = train_continuous(X_NUM, out_prefix=out_prefix, n_gmm_components=2,
                                                 mean_anchor_weight=0.0, gumbel_tau=1.0, quantile_loss_weight=0.0,
                                                 quantile_tail_share=0.1, quantile_tail_boost=3.0,
                                                 learning_rate=learning_rate, **COMMON)
    return beta, printed.getvalue()


@pytest.mark.parametrize("vae, learning_rate, stops_early", [
    ("categorical", 1e-3, False),
    ("categorical", 0.1, True),
    ("continuous", 1e-3, False),
    ("continuous", 0.05, True),
])
def test_the_returned_beta_is_the_last_printed_one(vae: str, learning_rate: float, stops_early: bool,
                                                   tmp_path: Path) -> None:
    """recorded_beta(returned beta) == the beta of the last epoch line, as the log shows it.

    Args:
        vae (str): Which VAE.
        learning_rate (float): Its learning rate (0.1 / 0.05 make these trainings stop early).
        stops_early (bool): Whether the training is expected to stop early.
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    beta, printed = _train(vae, learning_rate, str(tmp_path / "vae"))
    assert ("Early stopping triggered" in printed) == stops_early
    last_epoch_line = [line for line in printed.splitlines() if line.startswith("Epoch")][-1]
    assert recorded_beta(beta) == float(re.search(r"beta=(\d+\.\d+)", last_epoch_line).group(1))


@pytest.mark.parametrize("beta, recorded", [(0.0307849, 0.03078), (0.0307851, 0.03079), (0.5, 0.5), (0.01, 0.01)])
def test_recorded_beta_rounds_to_5_decimals(beta: float, recorded: float) -> None:
    """The recorded beta is the printed one: 5 decimals (also at a boundary, exactly as f"{beta:.5f}" prints it).

    Args:
        beta (float): A beta.
        recorded (float): Its recorded value.
    """
    assert recorded_beta(beta) == recorded
