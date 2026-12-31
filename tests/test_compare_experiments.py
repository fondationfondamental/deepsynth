"""Tests of tests/reproducibility/compare_experiments.py, on small fake experiment folders."""

from pathlib import Path

import numpy as np
import pytest

from tests.reproducibility.compare_experiments import DIFF, EXTRA, MISSING, SAME, compare, main


def make_experiment(parent: Path, name: str, files: dict[str, bytes]) -> Path:
    """Create a fake experiment folder.

    Args:
        parent (Path): Folder in which the experiment folder is created.
        name (str): Name of the experiment folder.
        files (dict[str, bytes]): Relative path -> content; '{folder}' in a content is
            replaced by the experiment folder name.

    Returns:
        Path: The experiment folder.
    """
    root = parent / name
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.replace(b"{folder}", name.encode()))
    return root


def npy_bytes(array: np.ndarray, tmp_path: Path) -> bytes:
    """Content of a .npy file holding array.

    Args:
        array (np.ndarray): Array to save.
        tmp_path (Path): Folder for the temporary file.

    Returns:
        bytes: The bytes of the saved .npy file.
    """
    path = tmp_path / "array.npy"
    np.save(path, array)
    return path.read_bytes()


@pytest.fixture
def base_files(tmp_path: Path) -> dict[str, bytes]:
    """Files of a typical experiment: config, metrics with paths inside the folder, an array, a log.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).

    Returns:
        dict[str, bytes]: Relative path -> content.
    """
    return {
        "config.yaml": b"# Date    : 2026-10-22 13:57:05\n# Git     : abc\nrun:\n  name: cohort_a\n",
        "vae_cat/run_metrics.csv": b"run,checkpoint\n1,experiments/{folder}/vae_cat/trained_model/vae_run1_vae.pth\n",
        "joint_latents/latents_joint.npy": npy_bytes(np.arange(12, dtype=np.float32).reshape(3, 4), tmp_path),
        "logs/vae_cat_train.log": b"epoch 1 ... 12.3 s\n",
    }


# ---- normal cases


def test_identical_folders_are_same(tmp_path: Path, base_files: dict[str, bytes]) -> None:
    """Two folders with the same files are reported the same, and the tool exits with 0.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
        base_files (dict[str, bytes]): Files of a typical experiment (fixture).
    """
    ref = make_experiment(tmp_path, "2026-10-22_cohort_a", base_files)
    new = make_experiment(tmp_path, "2026-10-23_cohort_a", base_files)
    assert {status for status, _ in compare(ref, new)} == {SAME}
    assert main([str(ref), str(new)]) == 0


def test_folder_name_inside_text_files_is_ignored(tmp_path: Path, base_files: dict[str, bytes]) -> None:
    # the metrics CSV of each run records paths inside its own folder
    """A file that names its own run folder is the same in both runs, even when one name is a prefix of the other.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
        base_files (dict[str, bytes]): Files of a typical experiment (fixture).
    """
    ref = make_experiment(tmp_path, "2026-10-22_cohort_a", base_files)
    new = make_experiment(tmp_path, "2026-10-22_cohort_a_2", base_files)   # reference name is a prefix of it
    assert dict((rel, status) for status, rel in compare(ref, new))["vae_cat/run_metrics.csv"] == SAME


# ---- edge cases: what is not a result is skipped


def test_logs_and_ds_store_are_skipped(tmp_path: Path, base_files: dict[str, bytes]) -> None:
    """logs/ and .DS_Store are not results: they are not compared.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
        base_files (dict[str, bytes]): Files of a typical experiment (fixture).
    """
    ref = make_experiment(tmp_path, "ref", {**base_files, ".DS_Store": b"a"})
    new = make_experiment(tmp_path, "new", {**base_files, "logs/vae_cat_train.log": b"epoch 1 ... 15.0 s\n"})
    rels = [rel for _, rel in compare(ref, new)]
    assert all(not rel.startswith("logs/") and rel != ".DS_Store" for rel in rels)
    assert main([str(ref), str(new)]) == 0


def test_config_header_is_ignored_but_settings_are_compared(tmp_path: Path, base_files: dict[str, bytes]) -> None:
    """The config.yaml header (date, commit) is ignored, but a changed setting is a difference.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
        base_files (dict[str, bytes]): Files of a typical experiment (fixture).
    """
    other_header = {**base_files, "config.yaml": b"# Date    : 2026-10-23 09:00:00\n# Git     : def\nrun:\n  name: cohort_a\n"}
    other_setting = {**base_files, "config.yaml": b"# Date    : 2026-10-22 13:57:05\n# Git     : abc\nrun:\n  name: cohort_b\n"}
    ref = make_experiment(tmp_path, "ref", base_files)
    assert compare(ref, make_experiment(tmp_path, "header", other_header))[0] == (SAME, "config.yaml")
    assert compare(ref, make_experiment(tmp_path, "setting", other_setting))[0] == (DIFF, "config.yaml")


# ---- invalid cases: a real difference is always reported


def test_one_changed_value_in_an_array_is_diff(tmp_path: Path, base_files: dict[str, bytes]) -> None:
    """The smallest possible change of one value in an array is reported, and the tool exits with 1.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
        base_files (dict[str, bytes]): Files of a typical experiment (fixture).
    """
    changed = np.arange(12, dtype=np.float32).reshape(3, 4)
    changed[2, 3] = np.nextafter(changed[2, 3], np.float32(100))   # smallest possible change
    ref = make_experiment(tmp_path, "ref", base_files)
    new = make_experiment(tmp_path, "new", {**base_files, "joint_latents/latents_joint.npy": npy_bytes(changed, tmp_path)})
    assert (DIFF, "joint_latents/latents_joint.npy") in compare(ref, new)
    assert main([str(ref), str(new)]) == 1


def test_missing_and_extra_files_are_reported(tmp_path: Path, base_files: dict[str, bytes]) -> None:
    """A file only in the reference is MISSING, a file only in the new run is EXTRA.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
        base_files (dict[str, bytes]): Files of a typical experiment (fixture).
    """
    without_array = {rel: c for rel, c in base_files.items() if not rel.endswith(".npy")}
    ref = make_experiment(tmp_path, "ref", base_files)
    new = make_experiment(tmp_path, "new", {**without_array, "diffusion/extra.csv": b"x\n1\n"})
    results = compare(ref, new)
    assert (MISSING, "joint_latents/latents_joint.npy") in results
    assert (EXTRA, "diffusion/extra.csv") in results
    assert main([str(ref), str(new)]) == 1


def test_missing_folder_exits_with_2(tmp_path: Path, base_files: dict[str, bytes]) -> None:
    """A folder that does not exist gives exit code 2 (never a false "same").

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
        base_files (dict[str, bytes]): Files of a typical experiment (fixture).
    """
    ref = make_experiment(tmp_path, "ref", base_files)
    assert main([str(ref), str(tmp_path / "does_not_exist")]) == 2
