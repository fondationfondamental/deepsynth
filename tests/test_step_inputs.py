"""Every step of the pipeline reads exactly what the original command-line pipeline gave it.

tests/golden/stage_kwargs.json holds, for 4 config variants, the values each step's script received
from the original pipeline (argv -> argparse), defaults included, with their types. It was recorded
from the original code, before the pipeline became pure Python.

Each step is now a function fn(cfg, experiment) whose first lines read its inputs from cfg and
experiment, under the names of the original options. This test runs just those lines and compares
what they produce with the golden values: same values AND same types (int 2 is not float 2.0,
which would change the bytes of some output files).

Six steps are one-line calls to a shared function (encode_joint_latents or decode_joint_latents):
for them, the test records the arguments of that call.
"""

import ast
import inspect
import json
import sys
from pathlib import Path

import pytest
import torch

from deepsynth.config import load_config
from deepsynth.experiment import Experiment
from deepsynth.diffusion.conditions import prepare_conditions
from deepsynth.diffusion.run import run_diffusion
from deepsynth.diffusion.search import search_diffusion
from deepsynth.evaluation.fidelity import evaluate_fidelity
from deepsynth.fusion import decode as fusion_decode
from deepsynth.fusion import encode as fusion_encode
from deepsynth.fusion.train import train_fusion
from deepsynth.preprocessing.build_dataset import build_dataset
from deepsynth.report.generate import write_report
from deepsynth.vae_cat.reconstruct import check_categorical_vae
from deepsynth.vae_cat.search import search_categorical_vae
from deepsynth.vae_cat.train import train_categorical_vae
from deepsynth.vae_continue.reconstruct import check_continuous_vae
from deepsynth.vae_continue.search import search_continuous_vae
from deepsynth.vae_continue.train import train_continuous_vae

TESTS = Path(__file__).parent
FIXTURE = TESTS / "fixtures" / "pipeline.config.yaml"
GOLDEN = json.loads((TESTS / "golden" / "stage_kwargs.json").read_text())["variants"]
EXPERIMENT_DIR = "experiments/FIXTURE_RUN"          # the folder the golden values were recorded with
DEFAULT_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Golden step name -> the step function that replaces it (same order as the pipeline).
STEPS = {
    "prepare_processed": build_dataset,
    "vae_cat_search": search_categorical_vae,
    "vae_cat_train": train_categorical_vae,
    "vae_cat_decode": check_categorical_vae,
    "vae_continue_search": search_continuous_vae,
    "vae_continue_train": train_continuous_vae,
    "vae_continue_decode": check_continuous_vae,
    "copy_latents": fusion_encode.copy_latents,
    "train_fusion": train_fusion,
    "encode_nocross": fusion_encode.encode_baseline,
    "reconstruct_nocross": fusion_decode.check_baseline,
    "encode_joint_latents": fusion_encode.encode_with_fusion,
    "reconstruct_joint_latents": fusion_decode.check_fusion,
    "prepare_conditions": prepare_conditions,
    "diffusion_search": search_diffusion,
    "diffusion_run": run_diffusion,
    "decode_joint_latents": fusion_decode.decode_synthetic,
    "evaluate_synthetic": evaluate_fidelity,
    "report_synthetic": write_report,
}
# The one-line steps: the shared function they call (its arguments are recorded).
SHARED = {
    "copy_latents": (fusion_encode, "encode_joint_latents"),
    "encode_nocross": (fusion_encode, "encode_joint_latents"),
    "encode_joint_latents": (fusion_encode, "encode_joint_latents"),
    "reconstruct_nocross": (fusion_decode, "decode_joint_latents"),
    "reconstruct_joint_latents": (fusion_decode, "decode_joint_latents"),
    "decode_joint_latents": (fusion_decode, "decode_joint_latents"),
}

# Options of the original scripts that no longer exist, with the only value the pipeline ever gave
# them (their default). The new code hard-codes exactly that behaviour.
REMOVED = {
    "vae_cat_decode": {"checkpoint": None, "latents": None, "device": None, "out_prefix": "vae_model"},
    "vae_continue_decode": {"checkpoint": None, "latents": None, "device": None, "out_prefix": "vae_model"},
    "train_fusion": {"device": "cuda"},       # always torch.device("cuda" if available else "cpu")
    "diffusion_search": {"best_vae_json": None, "vae_checkpoint": None, "device": DEFAULT_DEVICE},
    "diffusion_run": {"best_vae_json": None, "continuous_npy": None, "steps": None, "lr": None,
                      "num_timesteps": None, "scheduler": None, "device": DEFAULT_DEVICE,
                      "real_data_path": None, "sample": True, "skip_train": False, "model_path": None,
                      "correlation_restore": False},
}
RENAMED = {   # original option name -> the name it has now
    "vae_cat_search": {"search_grid": "grid", "search_fallback": "fallback"},
    "vae_continue_search": {"search_grid": "grid", "search_fallback": "fallback"},
    "diffusion_search": {"search_grid": "grid", "search_fallback": "fallback"},
    "train_fusion": {"cat_latents": "cat_latents_path", "cont_latents": "cont_latents_path"},
    "reconstruct_nocross": {"cat_model_dir": "vae_cat_model_dir", "cont_model_dir": "vae_cont_model_dir"},
    "reconstruct_joint_latents": {"cat_model_dir": "vae_cat_model_dir", "cont_model_dir": "vae_cont_model_dir"},
    "decode_joint_latents": {"cat_model_dir": "vae_cat_model_dir", "cont_model_dir": "vae_cont_model_dir"},
}
JSON_OPTIONS = ("search_grid", "search_fallback", "training", "score")
# Settings added after the recording, with the value that gives the original behaviour: the step must receive
# exactly that value (step -> option -> setting -> value).
ADDED = {
    "vae_cat_search": {"training": {"beta_error_sign": "target_minus_kld", "ordinal_expected_level": "sigmoid_sum"}},
    "vae_cat_train": {"training": {"beta_error_sign": "target_minus_kld", "ordinal_expected_level": "sigmoid_sum"}},
    "vae_continue_search": {"training": {"quantile_loss_weight": 0.0, "quantile_tail_share": 0.1,
                                         "quantile_tail_boost": 3.0, "missing_head_input": "latent_and_pattern",
                                         "min_component_std": 0, "reconstruction_average": "cells"},
                            "score": {"decoded_values": "mean", "tail_weight": 0.0, "tail_levels": [0.05]}},
    "vae_continue_train": {"training": {"quantile_loss_weight": 0.0, "quantile_tail_share": 0.1,
                                        "quantile_tail_boost": 3.0, "missing_head_input": "latent_and_pattern",
                                        "min_component_std": 0, "reconstruction_average": "cells"},
                           "score": {"decoded_values": "mean", "tail_weight": 0.0, "tail_levels": [0.05]}},
}
# The denoiser width: a fixed option of the original search and run, now a search setting (diffusion.search and
# diffusion.fallback). The search must get the original width as its only candidate and as its fallback; the run
# reads the searched width from best_phase.json, so the config must give it there and only there.
WIDTH_SEARCHED = ("diffusion_search", "diffusion_run")


def typed(value: object) -> object:
    """A value with the type of every element made explicit, so that 2 != 2.0 in comparisons.

    Args:
        value (object): A value (number, text, list, dict, ...).

    Returns:
        object: The same structure, with each scalar replaced by (type name, value).
    """
    if isinstance(value, dict):
        return {k: typed(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [typed(v) for v in value]
    return (type(value).__name__, value)


def input_lines(fn) -> object:
    """The input lines of a step (its leading assignments), compiled, ready to run.

    The input lines are the assignments right after the docstring, up to the first blank line.
    Only they are run (see read_inputs), not the work below.

    Args:
        fn (Callable): A step function fn(cfg, experiment).

    Returns:
        CodeType: The compiled input lines.
    """
    source = inspect.getsource(fn)
    lines = source.splitlines()
    func = ast.parse(source).body[0]
    body = func.body[1:]                                # skip the docstring
    block, previous_end = [], func.body[0].end_lineno
    for stmt in body:
        if not isinstance(stmt, ast.Assign):
            break
        if any(not line.strip() for line in lines[previous_end:stmt.lineno - 1]):
            break                                       # a blank line ends the input lines
        block.append(stmt)
        previous_end = stmt.end_lineno
    assert block, f"{fn.__name__}: no input lines found"
    code = compile(ast.Module(body=block, type_ignores=[]), fn.__code__.co_filename, "exec")
    return code


def read_inputs(fn, cfg, experiment: Experiment) -> dict:
    """Run the input lines of a step and return the variables they set.

    Args:
        fn (Callable): A step function.
        cfg (Config): The config.
        experiment (Experiment): The experiment folder.

    Returns:
        dict: Local name -> value.
    """
    namespace = dict(vars(sys.modules[fn.__module__]))
    namespace.update(cfg=cfg, experiment=experiment)
    before = set(namespace)
    exec(input_lines(fn), namespace)
    return {k: v for k, v in namespace.items() if k not in before or k in ("cfg", "experiment")}


def shared_call(name: str, fn, cfg, experiment: Experiment, monkeypatch: pytest.MonkeyPatch) -> dict:
    """The arguments a one-line step gives its shared function (defaults included).

    Args:
        name (str): Golden step name.
        fn (Callable): The step function.
        cfg (Config): The config.
        experiment (Experiment): The experiment folder.
        monkeypatch (pytest.MonkeyPatch): pytest fixture, to replace the shared function by a recorder.

    Returns:
        dict: Parameter name -> value.
    """
    module, attr = SHARED[name]
    original = getattr(module, attr)
    recorded = {}
    monkeypatch.setattr(module, attr, lambda **kwargs: recorded.update(kwargs))
    fn(cfg, experiment)
    bound = inspect.signature(original).bind(**recorded)
    bound.apply_defaults()
    return dict(bound.arguments)


def expected(name: str, parsed: dict, new: dict) -> dict:
    """What the step must receive now, from what the original script received.

    Args:
        name (str): Golden step name.
        parsed (dict): The values the original script parsed (golden).
        new (dict): What the step receives now (only used for visit_value).

    Returns:
        dict: The expected values, under their current names.
    """
    old = dict(parsed)
    for option, value in REMOVED.get(name, {}).items():
        assert old.pop(option) == value, f"{name}: the original pipeline gave {option} a non-default value"
    for option in JSON_OPTIONS:
        if option in old:
            old[option] = json.loads(old[option])                  # JSON text -> dict
    for option, settings in ADDED.get(name, {}).items():
        old[option] = {**old[option], **settings}
    for option, new_name in RENAMED.get(name, {}).items():
        old[new_name] = old.pop(option)
    if name in WIDTH_SEARCHED:
        width = old.pop("hidden_layers")
        diffusion = new["cfg"].diffusion
        assert list(diffusion.search.hidden_layers) == [width] and list(diffusion.fallback.hidden_layers) == width
        if name == "diffusion_search":
            old["grid"] = {**old["grid"], "hidden_layers": [width]}
            old["fallback"] = {**old["fallback"], "hidden_layers": width}
    if isinstance(old.get("phases"), str):
        old["phases"] = old["phases"].split(",")                   # "phase1,phase3" -> ["phase1", "phase3"]
    if name in ("copy_latents", "encode_nocross", "encode_joint_latents"):
        old.pop("data_csv")                                         # never read by the original code
        old["use_cross_attention"] = old["use_cross_attention"] and not old.pop("no_cross_attention")
    if name == "vae_continue_decode" and old["train_config"] is None:
        old["train_config"] = f"{old['model_dir']}/train_config.json"   # the original default
    if name == "diffusion_run" and old["num_samples"] != "real":
        old["num_samples"] = int(old["num_samples"])               # was text on the command line
    if name == "prepare_processed" and old["visit_value"] is not None:
        # the original script received the value as text and compared float(text) or the text:
        # the config value gives the same comparison
        assert str(new["visit_value"]) == old["visit_value"]
        old["visit_value"] = new["visit_value"]
    return old


CASES = [(variant, step["name"]) for variant in GOLDEN for step in GOLDEN[variant]["steps"]]


@pytest.mark.parametrize("variant, name", CASES, ids=[f"{v}-{n}" for v, n in CASES])
def test_step_reads_what_the_original_received(variant: str, name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The step reads exactly (values and types) what the original script received.

    Args:
        variant (str): Config variant (tables_visit, tables_no_visit, single_csv, num_samples_real).
        name (str): Golden step name.
        monkeypatch (pytest.MonkeyPatch): pytest fixture.
    """
    golden = GOLDEN[variant]
    parsed = next(s["parsed"] for s in golden["steps"] if s["name"] == name)
    cfg = load_config(str(FIXTURE), golden["overrides"])
    experiment = Experiment(EXPERIMENT_DIR)
    fn = STEPS[name]
    new = shared_call(name, fn, cfg, experiment, monkeypatch) if name in SHARED else read_inputs(fn, cfg, experiment)
    want = expected(name, parsed, new)
    missing = sorted(set(want) - set(new))
    assert not missing, f"{fn.__name__} does not read {missing}"
    assert typed({k: new[k] for k in want}) == typed(want)


@pytest.mark.parametrize("variant", list(GOLDEN))
def test_input_settings_match_build_dataset(variant: str) -> None:
    """input_settings (used by evaluate_tails) reads the input exactly as build_dataset does.

    Args:
        variant (str): Config variant (tables_visit, tables_no_visit, single_csv, num_samples_real).
    """
    from deepsynth.preprocessing.build_dataset import input_settings, read_input

    cfg = load_config(str(FIXTURE), GOLDEN[variant]["overrides"])
    new = read_inputs(build_dataset, cfg, Experiment(EXPERIMENT_DIR))
    settings = input_settings(cfg)
    assert set(settings) == set(inspect.signature(read_input).parameters)
    assert typed(settings) == typed({k: new[k] for k in settings})


def test_the_steps_follow_the_pipeline_order() -> None:
    """The golden steps and the functions above are the same 19, in the same order."""
    names = [s["name"] for s in GOLDEN["tables_visit"]["steps"]]
    assert names == list(STEPS)
