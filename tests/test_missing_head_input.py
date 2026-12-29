"""Tests of vae.continuous_training.missing_head_input: the missing cells first, then the values.

deepsynth/vae_continue/model.py (the head on the latent, observed_cells, decode_with_predicted_pattern, real_presence),
its use in vae_continue/decode.py, vae_continue/reconstruct.py and the fusion, the rebuild from saved weights and the
config check. Made-up data only.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from deepsynth.config import load_config
from deepsynth.fusion.cross_attention import decode_cont_features
from deepsynth.utils.vae_rebuild import load_state_dict_checked, read_sizes
from deepsynth.vae_continue.decode import decode_latents as decode_synthetic_latents
from deepsynth.vae_continue.model import (TabVAE, decode_with_predicted_pattern, observed_cells, real_presence,
                                          train_vae)
from deepsynth.vae_continue.reconstruct import decode_latents as reconstruct_latents

from test_pipeline_smoke import FIXTURE

N_COLS, Z_DIM, HIDDEN, K = 4, 3, 16, 2
COLUMNS = ["a", "b", "c", "d"]


def _model(missing_head_input: str, seed: int = 0) -> TabVAE:
    """A small untrained continuous VAE.

    Args:
        missing_head_input (str): "latent_and_pattern" or "latent".
        seed (int): Seed of the weights.

    Returns:
        TabVAE: The model, in eval mode.
    """
    torch.manual_seed(seed)
    model = TabVAE(N_COLS, hidden_dim=HIDDEN, z_dim=Z_DIM, n_gmm_components=K, missing_head_input=missing_head_input)
    return model.eval()


def _processed_csv(path: Path, n: int = 40) -> tuple[str, np.ndarray]:
    """A processed dataset (type row first) with known missing cells: column a full, the others partly missing.

    Args:
        path (Path): The CSV to write.
        n (int): Number of patients.

    Returns:
        tuple[str, np.ndarray]: The path and the real pattern (1 = observed).
    """
    rng = np.random.default_rng(1)
    values = rng.normal(size=(n, N_COLS))
    pattern = np.ones((n, N_COLS), dtype=np.float32)
    pattern[::4, 1] = 0          # b: 25 % missing
    pattern[::2, 2] = 0          # c: 50 % missing
    pattern[1::5, 3] = 0         # d: 20 % missing
    data = pd.DataFrame(np.where(pattern > 0, values, np.nan), columns=COLUMNS)
    data.insert(0, "patient_id", [f"P{i}" for i in range(n)])
    types = pd.DataFrame([[""] + ["continue"] * N_COLS], columns=data.columns)
    pd.concat([types, data.astype(object)], ignore_index=True).to_csv(path, index=False)
    return str(path), pattern


# ---------------------------------------------------------------------------
# The head and the choice of the missing cells
# ---------------------------------------------------------------------------


def test_with_latent_the_pattern_given_does_not_change_the_predicted_missing_cells() -> None:
    """The head reads the latent only: it cannot copy the pattern. The values still depend on the pattern."""
    model, z = _model("latent"), torch.randn(10, Z_DIM)
    full, empty = torch.ones(10, N_COLS), torch.zeros(10, N_COLS)
    with torch.no_grad():
        out_full, out_empty = model.decode_from_latent(z, full), model.decode_from_latent(z, empty)
    assert torch.equal(out_full[6], out_empty[6])
    assert not torch.equal(out_full[0], out_empty[0])


def test_with_latent_and_pattern_the_head_reads_the_pattern() -> None:
    """The model saved before the setting: its head reads the decoder state, which holds the pattern."""
    model, z = _model("latent_and_pattern"), torch.randn(10, Z_DIM)
    with torch.no_grad():
        logits_full = model.decode_from_latent(z, torch.ones(10, N_COLS))[6]
        logits_empty = model.decode_from_latent(z, torch.zeros(10, N_COLS))[6]
    assert not torch.equal(logits_full, logits_empty)


def test_each_column_keeps_its_real_share_of_observed_cells() -> None:
    """round(rate x rows) cells per column, the most probable ones; a full column gets no missing cell; ties keep the
    row order."""
    probs = torch.tensor([[0.9, 0.5, 0.1], [0.2, 0.5, 0.8], [0.6, 0.5, 0.3], [0.4, 0.5, 0.7]])
    pattern = observed_cells(probs, np.array([1.0, 0.5, 0.25]))
    assert pattern[:, 0].tolist() == [1, 1, 1, 1]
    assert pattern[:, 1].tolist() == [1, 1, 0, 0]
    assert pattern[:, 2].tolist() == [0, 1, 0, 0]


@pytest.mark.parametrize("rates, message", [
    (np.array([1.0, 0.5]), "2 presence rates for 3 columns"),
    (np.array([1.0, 0.5, 1.5]), "outside"),
])
def test_invalid_presence_rates_are_refused(rates: np.ndarray, message: str) -> None:
    """One rate per column, each between 0 and 1.

    Args:
        rates (np.ndarray): The rates.
        message (str): The expected error.
    """
    with pytest.raises(ValueError, match=message):
        observed_cells(torch.rand(4, 3), rates)


def test_the_decoder_receives_the_pattern_it_returns() -> None:
    """decode_with_predicted_pattern decodes with exactly the pattern it chose."""
    model, z = _model("latent"), torch.randn(20, Z_DIM)
    with torch.no_grad():
        outputs, pattern = decode_with_predicted_pattern(model, z, np.array([1.0, 0.75, 0.5, 0.8]))
        again = model.decode_from_latent(z, pattern)
    assert torch.equal(outputs[0], again[0])
    assert pattern.sum(dim=0).tolist() == [20, 15, 10, 16]


def test_the_old_model_cannot_be_decoded_in_the_new_order() -> None:
    """A model whose head reads the pattern is refused by decode_with_predicted_pattern."""
    with pytest.raises(ValueError, match="missing_head_input: latent"):
        decode_with_predicted_pattern(_model("latent_and_pattern"), torch.randn(3, Z_DIM), np.ones(N_COLS))


def test_an_unknown_setting_is_refused_by_the_model() -> None:
    """Only the two values of MISSING_HEAD_INPUTS."""
    with pytest.raises(ValueError, match="missing_head_input"):
        _model("pattern")


def test_the_real_pattern_is_read_in_row_order(tmp_path: Path) -> None:
    """real_presence skips the type row and keeps the rows; an unknown column is refused.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    csv, pattern = _processed_csv(tmp_path / "dataset.csv")
    assert np.array_equal(real_presence(csv, COLUMNS), pattern)
    with pytest.raises(ValueError, match=r"not in the dataset: \['e'\]"):
        real_presence(csv, ["a", "e"])


# ---------------------------------------------------------------------------
# Saved models
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("setting", ["latent_and_pattern", "latent"])
def test_the_setting_is_read_back_from_the_saved_weights(setting: str) -> None:
    """The layer names tell the setting; a model saved before it is rebuilt exactly as before (no new size key).

    Args:
        setting (str): The setting of the saved model.
    """
    state = _model(setting).state_dict()
    sizes = read_sizes(state, n_num=N_COLS)
    assert sizes.get("missing_head_input", "latent_and_pattern") == setting
    assert ("missing_head_input" in sizes) == (setting == "latent")
    rebuilt = TabVAE(N_COLS, **sizes)
    load_state_dict_checked(rebuilt, state)
    assert rebuilt.missing_head_input == setting


def test_training_builds_the_head_of_the_setting(tmp_path: Path) -> None:
    """train_vae passes the setting to the model it trains.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, N_COLS)).astype(np.float32)
    x[::3, 2] = np.nan
    model, *_ = train_vae(
        x, out_prefix=str(tmp_path / "vae"), batch_size=20, epochs=1, z_dim=Z_DIM, val_ratio=0.2, patience=1,
        beta_init=0.1, beta_min=0.01, beta_max=0.5, target_kld=1.0, Kp=0.01, Ki=0.001, hidden_dim=HIDDEN,
        corr_ssim_weight=0.0, n_gmm_components=K, learning_rate=1e-3, weight_decay=0.0, grad_clip=5.0,
        mask_weight=0.5, ssim_mask_threshold=0.3, ssim_alpha=0.5, ssim_min_batch=20, mean_anchor_weight=0.05,
        gumbel_tau=0.5, quantile_loss_weight=0.0, quantile_tail_share=0.1, quantile_tail_boost=3.0,
        missing_head_input="latent", device="cpu")
    assert model.missing_head_input == "latent" and hasattr(model, "dec_mask_latent")


# ---------------------------------------------------------------------------
# The decoding steps
# ---------------------------------------------------------------------------


def test_the_synthetic_decoding_decodes_with_the_pattern_of_its_output(tmp_path: Path,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    """decode.py with a latent model: the decoder gets exactly the pattern of the output table, and each column has
    its real share of missing cells (column a, full in the real data, has none).

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
        monkeypatch (pytest.MonkeyPatch): To record the pattern given to the decoder.
    """
    csv, real = _processed_csv(tmp_path / "dataset.csv")
    model, seen = _model("latent"), []
    original = model.decode_from_latent

    def recording(z: torch.Tensor, mask_num: torch.Tensor | None = None, *args: object) -> tuple:
        seen.append(mask_num.clone())
        return original(z, mask_num, *args)

    monkeypatch.setattr(model, "decode_from_latent", recording)
    torch.manual_seed(0)
    num, _, _ = decode_synthetic_latents(np.random.default_rng(2).normal(size=(40, Z_DIM)), model, torch.device("cpu"),
                                         processed_csv=csv, continuous_cols=COLUMNS)
    assert len(seen) == 1
    assert np.array_equal(seen[0].numpy(), (~np.isnan(num)).astype(np.float32))
    assert np.isnan(num).sum(axis=0).tolist() == (1 - real).sum(axis=0).astype(int).tolist()


def test_the_synthetic_decoding_needs_the_real_dataset_with_a_latent_model() -> None:
    """Without the processed dataset the real shares are unknown: refused, no silent fallback."""
    with pytest.raises(ValueError, match="needs processed_csv"):
        decode_synthetic_latents(np.zeros((3, Z_DIM)), _model("latent"), torch.device("cpu"))


def test_the_check_reconstruction_keeps_the_real_shares(tmp_path: Path) -> None:
    """reconstruct.py with a saved latent model: each column has its real number of missing cells.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    csv, real = _processed_csv(tmp_path / "dataset.csv")
    torch.save(_model("latent").state_dict(), tmp_path / "vae.pth")
    np.save(tmp_path / "latents.npy", np.random.default_rng(3).normal(size=(40, Z_DIM)).astype(np.float32))
    (tmp_path / "train_config.json").write_text(json.dumps({"continuous_cols": COLUMNS, "cat_cols": [],
                                                            "ord_cols": []}))
    out = tmp_path / "reconstructed.csv"
    reconstruct_latents(str(tmp_path / "vae.pth"), str(tmp_path / "latents.npy"), csv, str(out),
                        str(tmp_path / "train_config.json"), device="cpu")
    decoded = pd.read_csv(out, skiprows=[1])
    assert decoded[COLUMNS].isna().sum().tolist() == (1 - real).sum(axis=0).astype(int).tolist()


def test_an_old_model_still_decodes_without_the_real_dataset() -> None:
    """A latent_and_pattern model keeps the old path, which works without the processed dataset (byte identity with
    the code before the setting is checked outside the tests, on a saved model)."""
    model = _model("latent_and_pattern")
    torch.manual_seed(0)
    num, _, _ = decode_synthetic_latents(np.random.default_rng(2).normal(size=(10, Z_DIM)), model,
                                         torch.device("cpu"))
    assert num.shape == (10, N_COLS)


# ---------------------------------------------------------------------------
# The fusion
# ---------------------------------------------------------------------------


def test_the_fusion_decodes_with_the_real_pattern_of_its_patients() -> None:
    """With a latent model, decode_cont_features uses the pattern given; a wrong shape or no pattern is refused; an
    old model without pattern decodes as before."""
    model, z = _model("latent"), torch.randn(6, Z_DIM)
    pattern = torch.ones(6, N_COLS)
    pattern[0, 1] = 0
    with torch.no_grad():
        assert torch.equal(decode_cont_features(model, z, pattern), model.decode_from_latent(z, pattern)[0])
    with pytest.raises(ValueError, match="one row per patient of the latents"):
        decode_cont_features(model, z, torch.ones(5, N_COLS))
    with pytest.raises(ValueError, match="none was given"):
        decode_cont_features(model, z)
    old = _model("latent_and_pattern")
    with torch.no_grad():
        assert torch.equal(decode_cont_features(old, z), old.decode_from_latent(z)[0])


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def _load_with(tmp_path: Path, value: object):
    """Load the fixture config with vae.continuous_training.missing_head_input replaced (None removes it).

    Args:
        tmp_path (Path): Where to write the config.
        value (object): The value.

    Returns:
        Config: The loaded config.
    """
    cfg = yaml.safe_load(FIXTURE.read_text(encoding="utf-8"))
    if value is None:
        del cfg["vae"]["continuous_training"]["missing_head_input"]
    else:
        cfg["vae"]["continuous_training"]["missing_head_input"] = value
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return load_config(str(path))


def test_a_config_without_the_key_says_how_to_keep_its_behaviour(tmp_path: Path) -> None:
    """A config written before the setting existed: the message gives the line to add.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    with pytest.raises(SystemExit) as error:
        _load_with(tmp_path, None)
    message = str(error.value)
    assert "  - vae.continuous_training.missing_head_input: missing." in message
    assert "add this line under vae.continuous_training:\n          missing_head_input: latent_and_pattern" in message


def test_the_setting_is_read_and_an_unknown_value_refused(tmp_path: Path) -> None:
    """latent is read; any other text is refused.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    assert _load_with(tmp_path, "latent").vae.continuous_training.missing_head_input == "latent"
    with pytest.raises(SystemExit) as error:
        _load_with(tmp_path, "pattern")
    assert "vae.continuous_training.missing_head_input: must be one of ['latent_and_pattern', 'latent']" in str(
        error.value)
