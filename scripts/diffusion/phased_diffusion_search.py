import argparse
import json
import os
from dataclasses import dataclass, asdict
from typing import Iterable, List

import numpy as np
import pandas as pd
import torch

from scripts.diffusion.sample import sample as sample_diffusion
from scripts.diffusion.train import train


@dataclass
class DiffusionConfig:
    name: str
    steps: int
    lr: float
    num_timesteps: int
    scheduler: str = "cosine"
    sample_batch_size: int = 2000
    clip_low: float = -6.0
    clip_high: float = 6.0
    sample_cats: bool = False
    sample_ords: bool = False
    cat_temp: float = 1.0
    ord_temp: float = 1.0


def _latent_stats(path: str) -> dict:
    arr = np.load(path)
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    return {
        "latent_mean_abs": float(np.mean(np.abs(mean))),
        "latent_std_abs_err": float(np.mean(np.abs(std - 1.0))),
        "latent_min": float(arr.min()),
        "latent_max": float(arr.max()),
    }


def _score(stats: dict) -> float:
    return stats["latent_mean_abs"] + stats["latent_std_abs_err"]


def _run_config(
    cfg: DiffusionConfig,
    args: argparse.Namespace,
    model_params: dict,
    T_dict: dict,
) -> dict:
    run_dir = os.path.join(args.parent_root, cfg.name)
    os.makedirs(run_dir, exist_ok=True)

    train(
        parent_dir=run_dir,
        latent_npy=args.latent_npy,
        steps=cfg.steps,
        batch_size=args.batch_size,
        lr=cfg.lr,
        weight_decay=args.weight_decay,
        num_timesteps=cfg.num_timesteps,
        model_type="mlp",
        model_params=model_params,
        gaussian_loss_type=args.gaussian_loss_type,
        scheduler=cfg.scheduler,
        T_dict=T_dict,
        device=torch.device(args.device),
        seed=args.seed,
    )

    num_samples = args.num_samples
    if num_samples is None:
        if args.latent_npy and os.path.exists(args.latent_npy):
            num_samples = int(np.load(args.latent_npy, mmap_mode="r").shape[0])
        else:
            x_num_path = os.path.join(run_dir, "vae_latents_dataset", "X_num_train.npy")
            x_cat_path = os.path.join(run_dir, "vae_latents_dataset", "X_cat_train.npy")
            if os.path.exists(x_num_path):
                num_samples = int(np.load(x_num_path, mmap_mode="r").shape[0])
            elif os.path.exists(x_cat_path):
                num_samples = int(np.load(x_cat_path, mmap_mode="r").shape[0])
            else:
                raise ValueError("num_samples is required when no dataset arrays are found.")

    sample_diffusion(
        parent_dir=run_dir,
        real_data_path=os.path.join(run_dir, "vae_latents_dataset"),
        batch_size=cfg.sample_batch_size,
        num_samples=num_samples,
        model_type="mlp",
        model_params=model_params,
        model_path=os.path.join(run_dir, "model_ema.pt"),
        num_timesteps=cfg.num_timesteps,
        gaussian_loss_type=args.gaussian_loss_type,
        scheduler=cfg.scheduler,
        T_dict=T_dict,
        clip_low=cfg.clip_low,
        clip_high=cfg.clip_high,
        device=torch.device(args.device),
        seed=args.seed,
    )

    latents_path = os.path.join(run_dir, "X_num_train.npy")
    stats = _latent_stats(latents_path)
    return {
        **asdict(cfg),
        "run_dir": run_dir,
        **stats,
        "score": _score(stats),
    }


def _phase1_configs() -> List[DiffusionConfig]:
    configs = []
    for steps in [5000, 10000]:
        for lr in [1e-4, 5e-5, 2e-5]:
            for num_timesteps in [1000, 2000]:
                for clip_low, clip_high in [(-4.0, 4.0), (-6.0, 6.0)]:
                    name = f"p1_s{steps}_lr{lr}_t{num_timesteps}_clip{clip_low}_{clip_high}"
                    configs.append(
                        DiffusionConfig(
                            name=name,
                            steps=steps,
                            lr=lr,
                            num_timesteps=num_timesteps,
                            clip_low=clip_low,
                            clip_high=clip_high,
                        )
                    )
    return configs


def _phase2_configs(best: DiffusionConfig) -> List[DiffusionConfig]:
    configs = []
    for cat_temp in [1.2, 1.5, 2.0]:
        for ord_temp in [1.2, 1.5, 2.0]:
            name = f"p2_ct{cat_temp}_ot{ord_temp}"
            configs.append(
                DiffusionConfig(
                    name=name,
                    steps=best.steps,
                    lr=best.lr,
                    num_timesteps=best.num_timesteps,
                    scheduler=best.scheduler,
                    clip_low=best.clip_low,
                    clip_high=best.clip_high,
                    sample_cats=True,
                    sample_ords=True,
                    cat_temp=cat_temp,
                    ord_temp=ord_temp,
                )
            )
    return configs


def _phase3_configs(best: DiffusionConfig) -> List[DiffusionConfig]:
    configs = []
    for steps in [10000, 20000]:
        for lr in [2e-5, 1e-5]:
            for scheduler in ["cosine", "linear"]:
                name = f"p3_s{steps}_lr{lr}_sch{scheduler}"
                configs.append(
                    DiffusionConfig(
                        name=name,
                        steps=steps,
                        lr=lr,
                        num_timesteps=best.num_timesteps,
                        scheduler=scheduler,
                        clip_low=best.clip_low,
                        clip_high=best.clip_high,
                        sample_cats=best.sample_cats,
                        sample_ords=best.sample_ords,
                        cat_temp=best.cat_temp,
                        ord_temp=best.ord_temp,
                    )
                )
    return configs


def _run_phase(name: str, configs: Iterable[DiffusionConfig], args, model_params, T_dict) -> List[dict]:
    results = []
    for cfg in configs:
        print(f"[PHASE {name}] Running {cfg.name}")
        results.append(_run_config(cfg, args, model_params, T_dict))
    return results


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--best_vae_json", default=None, help="JSON with best VAE run (latents_file).")
    p.add_argument("--latent_npy", default="data/AllSZ_latents_test_run4.npy")
    p.add_argument("--parent_root", default="exp/diffusion_search")
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--num_timesteps", type=int, default=1000)
    p.add_argument("--scheduler", default="cosine")
    p.add_argument("--gaussian_loss_type", default="mse")
    p.add_argument("--device", default=("cuda" if torch.cuda.is_available() else "cpu"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--phases", default="phase1,phase2,phase3")
    p.add_argument("--num_samples", type=int, default=None)
    args = p.parse_args()

    if args.best_vae_json:
        with open(args.best_vae_json, "r", encoding="utf-8") as f:
            best_vae = json.load(f)
        best_latents = best_vae.get("latents_file")
        if not best_latents:
            raise ValueError("best_vae_json must include 'latents_file'.")
        args.latent_npy = best_latents

    model_params = {
        "num_classes": 0,
        "is_y_cond": True,
        "rtdl_params": {
            "d_layers": [256, 256],
            "dropout": 0.0,
        },
    }

    T_dict = {
        "seed": args.seed,
        "normalization": None,
        "num_nan_policy": None,
        "cat_nan_policy": None,
        "cat_min_frequency": None,
        "cat_encoding": None,
        "y_policy": "default",
    }

    phases = {"phase1", "phase2", "phase3"}
    os.makedirs(args.parent_root, exist_ok=True)

    results = []

    if "phase1" in phases:
        phase1_results = _run_phase("1", _phase1_configs(), args, model_params, T_dict)
        results.extend(phase1_results)
        best_p1 = min(phase1_results, key=lambda r: r["score"])
        with open(os.path.join(args.parent_root, "best_phase1.json"), "w", encoding="utf-8") as f:
            json.dump(best_p1, f, indent=2)
    else:
        best_p1 = {"steps": 5000, "lr": 2e-5, "num_timesteps": 2000, "clip_low": -4.0, "clip_high": 4.0}

    if "phase2" in phases:
        if best_p1 is None:
            raise ValueError("phase2 requires phase1 (best config).")
        best_name = best_p1.get(
            "name",
            f"p1_s{best_p1['steps']}_lr{best_p1['lr']}_t{best_p1['num_timesteps']}_clip{best_p1.get('clip_low', -6.0)}_{best_p1.get('clip_high', 6.0)}",
        )
        best_cfg = DiffusionConfig(
            name=best_name,
            steps=int(best_p1["steps"]),
            lr=float(best_p1["lr"]),
            num_timesteps=int(best_p1["num_timesteps"]),
            scheduler=best_p1.get("scheduler", "cosine"),
            sample_batch_size=int(best_p1.get("sample_batch_size", 2000)),
            clip_low=float(best_p1.get("clip_low", -6.0)),
            clip_high=float(best_p1.get("clip_high", 6.0)),
        )
        phase2_results = _run_phase("2", _phase2_configs(best_cfg), args, model_params, T_dict)
        results.extend(phase2_results)
        best_p2 = min(phase2_results, key=lambda r: r["score"])
        with open(os.path.join(args.parent_root, "best_phase2.json"), "w", encoding="utf-8") as f:
            json.dump(best_p2, f, indent=2)

    if "phase3" in phases:
        if "phase2" in phases:
            best_phase2_path = os.path.join(args.parent_root, "best_phase2.json")
            if not os.path.exists(best_phase2_path):
                raise ValueError("phase3 requires best_phase2.json (run phase2 first).")
            with open(best_phase2_path, "r", encoding="utf-8") as f:
                best_p2 = json.load(f)
            best_cfg = DiffusionConfig(
                name=best_p2["name"],
                steps=int(best_p2["steps"]),
                lr=float(best_p2["lr"]),
                num_timesteps=int(best_p2["num_timesteps"]),
                scheduler=best_p2["scheduler"],
                sample_batch_size=int(best_p2["sample_batch_size"]),
                clip_low=float(best_p2.get("clip_low", -6.0)),
                clip_high=float(best_p2.get("clip_high", 6.0)),
                sample_cats=bool(best_p2.get("sample_cats", False)),
                sample_ords=bool(best_p2.get("sample_ords", False)),
                cat_temp=float(best_p2.get("cat_temp", 1.0)),
                ord_temp=float(best_p2.get("ord_temp", 1.0)),
            )
        elif best_p1 is not None:
            best_cfg = DiffusionConfig(
                name=best_p1["name"],
                steps=int(best_p1["steps"]),
                lr=float(best_p1["lr"]),
                num_timesteps=int(best_p1["num_timesteps"]),
                scheduler=best_p1["scheduler"],
                sample_batch_size=int(best_p1["sample_batch_size"]),
                clip_low=float(best_p1.get("clip_low", -6.0)),
                clip_high=float(best_p1.get("clip_high", 6.0)),
            )
        else:
            raise ValueError("phase3 requires phase1 (best config).")

        phase3_results = _run_phase("3", _phase3_configs(best_cfg), args, model_params, T_dict)
        results.extend(phase3_results)
        best_p3 = min(phase3_results, key=lambda r: r["score"])
        with open(os.path.join(args.parent_root, "best_phase3.json"), "w", encoding="utf-8") as f:
            json.dump(best_p3, f, indent=2)

    if results:
        pd.DataFrame(results).to_csv(os.path.join(args.parent_root, "diffusion_search_results.csv"), index=False)


if __name__ == "__main__":
    main()
