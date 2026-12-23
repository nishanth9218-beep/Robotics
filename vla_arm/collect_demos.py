"""Collect domain-randomized pick-sort-and-place demonstrations using Oracle IK."""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import List

import numpy as np

from .env import OraclePickPlaceExpert, VLAManipulationEnv


def collect_demonstrations(
    output_path: pathlib.Path,
    num_episodes: int = 180,
    seed: int = 42,
    randomize_lighting: bool = True,
    image_size: tuple[int, int] = (96, 128),
    num_points: int = 256,
) -> dict:
    """Collect successful domain-randomized demonstrations and save to .npz."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    all_oh: List[np.ndarray] = []
    all_wr: List[np.ndarray] = []
    all_pcd: List[np.ndarray] = []
    all_prop: List[np.ndarray] = []
    all_act: List[np.ndarray] = []
    all_instr: List[str] = []
    ep_lengths: List[int] = []

    attempts = 0
    successes = 0
    max_attempts = int(num_episodes * 1.5) + 10

    with VLAManipulationEnv(
        image_size=image_size,
        num_points=num_points,
        randomize_lighting=randomize_lighting,
        extreme_lighting=False,
        seed=seed,
    ) as env:
        expert = OraclePickPlaceExpert(env)
        while successes < num_episodes and attempts < max_attempts:
            ep_seed = seed * 1000 + attempts
            attempts += 1
            num_items = int(1 + (attempts % 3)) if attempts % 5 == 0 else 3
            traj, metrics = expert.run_episode(
                seed=ep_seed, num_items=num_items, use_unseen_shapes=False
            )
            if not metrics["success"]:
                continue

            all_oh.append(traj["overhead_rgb"])
            all_wr.append(traj["wrist_rgb"])
            all_pcd.append(traj["pointcloud"])
            all_prop.append(traj["proprio"])
            all_act.append(traj["action"])
            all_instr.append(str(traj["instruction"]))
            ep_lengths.append(len(traj["action"]))
            successes += 1

            if successes % 20 == 0 or successes == num_episodes:
                print(
                    f"[collect_demos] {successes}/{num_episodes} successful episodes "
                    f"(attempts={attempts}, last={metrics['target_color']} {metrics['target_shape']})"
                )

    if successes == 0:
        raise RuntimeError("No successful demonstrations were collected.")

    np.savez_compressed(
        output_path,
        overhead_rgb=np.concatenate(all_oh, axis=0),
        wrist_rgb=np.concatenate(all_wr, axis=0),
        pointcloud=np.concatenate(all_pcd, axis=0),
        proprio=np.concatenate(all_prop, axis=0),
        action=np.concatenate(all_act, axis=0),
        ep_lengths=np.asarray(ep_lengths, dtype=np.int32),
        instructions=np.asarray(all_instr, dtype=object),
    )

    summary = {
        "episodes_collected": successes,
        "attempts": attempts,
        "total_steps": int(sum(ep_lengths)),
        "output_path": str(output_path),
    }
    meta_path = output_path.with_suffix(".json")
    meta_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[collect_demos] Saved {summary['total_steps']} steps to {output_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect VLA demonstrations in MuJoCo.")
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=pathlib.Path("vla_arm/data/demos.npz"),
    )
    parser.add_argument("--episodes", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-rand", action="store_true")
    args = parser.parse_args()
    collect_demonstrations(
        output_path=args.output,
        num_episodes=args.episodes,
        seed=args.seed,
        randomize_lighting=not args.no_rand,
    )


if __name__ == "__main__":
    main()
