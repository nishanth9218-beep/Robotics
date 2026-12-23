"""Evaluate Classical Impedance Baseline vs Residual RL (USB-C) & DDR5 Snap-Fit in C++20 closed loop."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tactile_rt.env.ddr5_insertion_env import Ddr5InsertionEnv
from tactile_rt.env.usbc_insertion_env import UsbcEnvConfig, UsbcInsertionEnv


def eval_usbc(
    episodes: int,
    weights_path: str | None,
    seed: int = 2026,
    enable_spiral_search: bool = True,
) -> dict[str, float]:
    env = UsbcInsertionEnv(
        UsbcEnvConfig(
            use_cpp_impedance=True,
            enable_spiral_search=enable_spiral_search,
            cpp_weights_path=weights_path,
        ),
        seed=seed,
    )

    successes = 0
    insert_times: list[float] = []
    peak_forces: list[float] = []
    final_depths: list[float] = []

    for _ in range(episodes):
        env.reset()
        info = {}
        for _step in range(env._max_policy_steps):
            _, _, terminated, truncated, info = env.step(None)
            if terminated or truncated:
                break
        if info.get("success", False):
            successes += 1
            insert_times.append(float(info["elapsed_s"]))
        peak_forces.append(float(info["peak_force_n"]))
        final_depths.append(float(info["insertion_depth_mm"]))

    return {
        "episodes": float(episodes),
        "success_rate_pct": 100.0 * successes / episodes,
        "mean_insert_time_s": float(np.mean(insert_times)) if insert_times else float("nan"),
        "p95_insert_time_s": float(np.percentile(insert_times, 95)) if insert_times else float("nan"),
        "mean_peak_force_n": float(np.mean(peak_forces)),
        "max_peak_force_n": float(np.max(peak_forces)),
        "mean_depth_mm": float(np.mean(final_depths)),
    }


def eval_ddr5(episodes: int = 30, seed: int = 7) -> dict[str, float]:
    env = Ddr5InsertionEnv(seed=seed)
    successes = 0
    latch_times: list[float] = []
    peak_forces: list[float] = []
    post_latch_fz: list[float] = []

    for _ in range(episodes):
        env.reset()
        info = {}
        for _step in range(env._max_policy_steps):
            _, _, terminated, truncated, info = env.step(None)
            if terminated or truncated:
                break
        if info.get("success", False):
            successes += 1
            if info["latch_time_s"] is not None:
                latch_times.append(float(info["latch_time_s"]))
        peak_forces.append(float(info["peak_axial_force_n"]))
        post_latch_fz.append(float(info["post_latch_cmd_fz_n"]))

    return {
        "episodes": float(episodes),
        "success_rate_pct": 100.0 * successes / episodes,
        "mean_latch_time_s": float(np.mean(latch_times)) if latch_times else float("nan"),
        "mean_peak_axial_force_n": float(np.mean(peak_forces)),
        "max_post_latch_cmd_fz_n": float(np.max(post_latch_fz)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--ddr5-episodes", type=int, default=30)
    parser.add_argument("--weights", type=Path, default=Path("models/usbc_residual_mlp.bin"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    usbc_base = eval_usbc(args.episodes, weights_path=None, seed=args.seed, enable_spiral_search=True)
    usbc_res = eval_usbc(args.episodes, weights_path=str(args.weights), seed=args.seed, enable_spiral_search=True)
    ddr5_res = eval_ddr5(args.ddr5_episodes, seed=7)

    print("\n=== Blind 0.02 mm USB-C Insertion Benchmark (1 kHz C++20 Controller, mu=[0.15,0.45]) ===")
    print(f"Baseline (Classical Impedance + Spiral): {usbc_base}")
    print(f"Residual RL + C++ Impedance (64D TRT1):  {usbc_res}")
    print("\n=== Snap-Fit DDR5 RAM Insertion Benchmark (1 kHz C++20 Latch Cutoff) ===")
    print(f"DDR5 Impedance + Force-Drop Cutoff:      {ddr5_res}")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(
                {"usbc_baseline": usbc_base, "usbc_residual_rl_cpp": usbc_res, "ddr5_snap_fit": ddr5_res},
                f,
                indent=2,
            )


if __name__ == "__main__":
    main()
