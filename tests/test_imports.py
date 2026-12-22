"""The rules of the code base (docs/ARCHITECTURE.md): plain Python, nothing runs at import.

- No subprocess, no sys.path / PYTHONPATH tricks anywhere in deepsynth/.
- The step modules have no argparse: their command line is run_from_command_line (experiment.py).
- Every step of the pipeline is a function fn(cfg, experiment).
- Importing a step module runs nothing (even with a nonsense sys.argv).
- Importing run_pipeline.py loads no step module (each step's fresh process re-imports it).
"""

import ast
import importlib
import inspect
import sys
from pathlib import Path

import pytest

from deepsynth.utils.process import run_in_fresh_process

ROOT = Path(__file__).parent.parent
SOURCES = sorted((ROOT / "deepsynth").rglob("*.py"))
STEPS = {   # step module -> its step functions
    "deepsynth.preprocessing.build_dataset": ["build_dataset"],
    "deepsynth.analysis.bound_counts": ["bound_counts"],
    "deepsynth.analysis.latent_pca": ["latent_pca"],
    "deepsynth.vae_cat.search": ["search_categorical_vae"],
    "deepsynth.vae_cat.train": ["train_categorical_vae"],
    "deepsynth.vae_cat.reconstruct": ["check_categorical_vae"],
    "deepsynth.vae_continue.search": ["search_continuous_vae"],
    "deepsynth.vae_continue.train": ["train_continuous_vae"],
    "deepsynth.vae_continue.reconstruct": ["check_continuous_vae"],
    "deepsynth.fusion.encode": ["copy_latents", "encode_baseline", "encode_with_fusion"],
    "deepsynth.fusion.train": ["train_fusion"],
    "deepsynth.fusion.decode": ["check_baseline", "check_fusion", "decode_synthetic"],
    "deepsynth.diffusion.conditions": ["prepare_conditions"],
    "deepsynth.diffusion.search": ["search_diffusion"],
    "deepsynth.diffusion.run": ["run_diffusion"],
    "deepsynth.evaluation.fidelity": ["evaluate_fidelity"],
    "deepsynth.evaluation.stages": ["evaluate_stages"],
    "deepsynth.evaluation.tails": ["evaluate_tails"],
    "deepsynth.evaluation.latents": ["evaluate_latents"],
    "deepsynth.evaluation.privacy": ["evaluate_privacy"],
    "deepsynth.report.generate": ["write_report"],
}
STEP_MODULES = list(STEPS)


def _imports(path: Path) -> set[str]:
    """Top-level module names imported by a file.

    Args:
        path (Path): A Python file.

    Returns:
        set[str]: e.g. {"argparse", "numpy"}.
    """
    names = set()
    for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(n, ast.Import):
            names |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
            names.add(n.module.split(".")[0])
    return names


def test_no_subprocess_anywhere() -> None:
    """No module of deepsynth/ imports subprocess."""
    assert [str(p.relative_to(ROOT)) for p in SOURCES if "subprocess" in _imports(p)] == []


def test_no_import_path_tricks() -> None:
    """No module of deepsynth/ touches sys.path or PYTHONPATH."""
    offenders = []
    for p in SOURCES:
        for n in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if (isinstance(n, ast.Attribute) and n.attr == "path" and isinstance(n.value, ast.Name)
                    and n.value.id == "sys") or (isinstance(n, ast.Constant) and n.value == "PYTHONPATH"):
                offenders.append(str(p.relative_to(ROOT)))
    assert offenders == []


def test_step_modules_have_no_argparse() -> None:
    """The step modules have no argparse of their own (their command line is run_from_command_line)."""
    files = [ROOT / (m.replace(".", "/") + ".py") for m in STEP_MODULES]
    assert [str(p.relative_to(ROOT)) for p in files if "argparse" in _imports(p)] == []


def test_nested_fresh_process_calls_name_every_argument() -> None:
    """Inside deepsynth/, run_in_fresh_process gets the function, then only named arguments.

    The helpers it starts take keyword-only arguments: a positional argument (such as a dict
    of arguments) would only fail when the pipeline reaches that call.
    """
    calls, offenders = 0, []
    for p in SOURCES:
        for n in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "run_in_fresh_process":
                calls += 1
                if len(n.args) != 1 or isinstance(n.args[0], ast.Starred):
                    offenders.append(f"{p.relative_to(ROOT)}:{n.lineno}")
    assert calls > 0                                    # the check found the calls it is meant to check
    assert offenders == []


@pytest.mark.parametrize("module", STEP_MODULES)
def test_every_step_is_fn_cfg_experiment(module: str) -> None:
    """Every step function takes exactly (cfg, experiment), and its module can run it alone.

    Args:
        module (str): Name of a step module.
    """
    loaded = importlib.import_module(module)
    for name in STEPS[module]:
        assert list(inspect.signature(getattr(loaded, name)).parameters) == ["cfg", "experiment"], name
    assert "run_from_command_line" in vars(loaded)


def _import_steps_with_nonsense_argv(out: str) -> None:
    """In a fresh process: import every step module while sys.argv is nonsense, then write their names.

    Args:
        out (str): File that receives the names of the imported modules.
    """
    sys.argv = ["nonsense", "--not-an-option", "x"]
    names = [importlib.import_module(name).__name__ for name in STEP_MODULES]
    Path(out).write_text("\n".join(names))


def test_importing_a_step_module_runs_nothing(tmp_path: Path) -> None:
    """Every step module imports without running anything, even with a nonsense sys.argv.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    out = tmp_path / "imported.txt"
    run_in_fresh_process(_import_steps_with_nonsense_argv, str(out))
    assert out.read_text().splitlines() == STEP_MODULES


def _modules_loaded_by_run_pipeline(out: str) -> None:
    """In a fresh process: import run_pipeline.py, then write the step modules and torch if loaded.

    Args:
        out (str): File that receives the names of the loaded modules (step modules and torch).
    """
    sys.path.insert(0, str(ROOT))
    importlib.import_module("run_pipeline")
    loaded = sorted(name for name in sys.modules if name in STEP_MODULES or name == "torch")
    Path(out).write_text("\n".join(loaded))


def test_run_pipeline_loads_no_step_when_imported(tmp_path: Path) -> None:
    """Importing run_pipeline.py (as each step's fresh process does) loads no step module and no torch.

    Args:
        tmp_path (Path): Temporary folder (pytest fixture).
    """
    out = tmp_path / "loaded.txt"
    run_in_fresh_process(_modules_loaded_by_run_pipeline, str(out))
    assert out.read_text() == ""
