"""Closed-loop evaluation of System 2 Task Planner + Grasp Recovery Critic."""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Dict, List

import mujoco
import numpy as np

from .env import VLAManipulationEnv
from .evaluate_vla import VLAPolicyRunner
from .planner import System2VLAController
from .scene_builder import BIN_SPECS


def evaluate_with_critic(
    checkpoint_path: pathlib.Path,
    episodes_per_regime: int = 10,
    max_steps: int = 90,
    seed: int = 777,
    device_str: str = "auto",
) -> Dict[str, object]:
    """Evaluate PointCloudVLA + GraspRecoveryCritic across all 3 test regimes."""
    runner = VLAPolicyRunner(checkpoint_path, device_str=device_str)
    regimes = [
        ("nominal_seen", False, False, False),
        ("extreme_lighting_seen", True, True, False),
        ("extreme_lighting_unseen", True, True, True),
    ]

    report: Dict[str, object] = {}
    for regime_name, rand_light, ext_light, unseen_shapes in regimes:
        results: List[Dict[str, object]] = []
        total_retries = 0
        with VLAManipulationEnv(
            num_points=256,
            randomize_lighting=rand_light,
            extreme_lighting=ext_light,
            seed=seed,
        ) as env:
            for ep in range(episodes_per_regime):
                ep_seed = seed * 100 + ep + (5000 if unseen_shapes else 0)
                obs = env.reset(
                    seed=ep_seed,
                    num_items=3,
                    use_unseen_shapes=unseen_shapes,
                )
                ctrl = System2VLAController(runner, max_steps_per_goal=max_steps, max_retries_per_goal=2)
                ctrl.reset(obs.instruction, obs)

                for _ in range(max_steps):
                    act, _, all_done = ctrl.step(obs)
                    obs = env.step_ee_action(act)
                    if all_done:
                        break
                    # Early exit once item settles inside its target bin
                    bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, env.meta.target_item.body_name)
                    ip = env.data.xpos[bid]
                    bx, by, _ = BIN_SPECS[env.meta.target_item.target_bin]
                    if abs(ip[0] - bx) <= 0.08 and abs(ip[1] - by) <= 0.08 and 0.0 <= float(ip[2]) <= 0.065:
                        break

                metrics = env.measure_success()
                metrics["retries_triggered"] = ctrl.critic.slip_events
                total_retries += ctrl.critic.slip_events
                results.append(metrics)

        n_succ = sum(1 for r in results if r["success"])
        n_pick = sum(1 for r in results if r["picked_up"])
        avg_dist = float(np.mean([r["dist_to_bin_m"] for r in results]))
        report[regime_name] = {
            "episodes": episodes_per_regime,
            "success_rate": n_succ / max(episodes_per_regime, 1),
            "pickup_rate": n_pick / max(episodes_per_regime, 1),
            "mean_dist_to_bin_m": avg_dist,
            "total_retries": total_retries,
            "details": results,
        }
        print(
            f"[eval_sys2] {regime_name}: "
            f"success={n_succ}/{episodes_per_regime} ({100*n_succ/episodes_per_regime:.1f}%), "
            f"picked={n_pick}/{episodes_per_regime}, retries={total_retries}, mean_dist={avg_dist:.3f}m"
        )
    return report


def evaluate_multistep_planner(
    checkpoint_path: pathlib.Path,
    episodes: int = 5,
    seed: int = 888,
    device_str: str = "auto",
) -> Dict[str, object]:
    """Evaluate System 2 decomposition on multi-object commands ('sort all ...')."""
    runner = VLAPolicyRunner(checkpoint_path, device_str=device_str)
    prompts = (
        "sort all irregular objects into their matching bins",
        "pick up the red irregular item and place it in the red bin, then sort the blue part into the right bin",
    )

    ep_results = []
    with VLAManipulationEnv(num_points=256, randomize_lighting=True, extreme_lighting=False, seed=seed) as env:
        for ep in range(episodes):
            obs = env.reset(seed=seed * 10 + ep, num_items=2, use_unseen_shapes=(ep % 2 == 1))
            c0, c1 = env.meta.items[0].color, env.meta.items[1].color
            b0, b1 = BIN_SPECS[c0][2], BIN_SPECS[c1][2]
            if ep % 2 == 0:
                cmd = "sort all irregular objects into their matching bins"
            else:
                cmd = f"pick up the {c0} irregular item and place it in the {c0} bin, then sort the {c1} part into the {b1} bin"
            ctrl = System2VLAController(runner, max_steps_per_goal=75, max_retries_per_goal=2)
            goals = ctrl.reset(cmd, obs)

            for _ in range(80 * len(goals)):
                act, _, all_done = ctrl.step(obs)
                obs = env.step_ee_action(act)
                if all_done:
                    break

            for _ in range(50):
                mujoco.mj_step(env.model, env.data)
            mujoco.mj_forward(env.model, env.data)

            sorted_count = 0
            for it in env.meta.items:
                bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, it.body_name)
                p = env.data.xpos[bid]
                bx, by, _ = BIN_SPECS[it.target_bin]
                if abs(p[0] - bx) <= 0.085 and abs(p[1] - by) <= 0.085 and 0.0 <= float(p[2]) <= 0.075:
                    sorted_count += 1
            ep_results.append(
                {
                    "command": cmd,
                    "subgoals_planned": len(goals),
                    "items_sorted": sorted_count,
                    "total_items": len(env.meta.items),
                }
            )
            print(
                f"[eval_sys2_multi] ep={ep} subgoals={len(goals)} sorted={sorted_count}/{len(env.meta.items)} cmd={cmd!r}"
            )

    total_sorted = sum(r["items_sorted"] for r in ep_results)
    total_items = sum(r["total_items"] for r in ep_results)
    return {
        "episodes": episodes,
        "item_sort_rate": total_sorted / max(total_items, 1),
        "details": ep_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate System 2 Planner + Recovery Critic.")
    parser.add_argument("--ckpt", type=pathlib.Path, default=pathlib.Path("vla_arm/checkpoints/vla_best.pt"))
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("vla_arm/eval_outputs/sys2_report.json"))
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    critic_rep = evaluate_with_critic(args.ckpt, episodes_per_regime=args.episodes, device_str=args.device)
    multi_rep = evaluate_multistep_planner(args.ckpt, episodes=5, device_str=args.device)
    full = {"critic_regimes": critic_rep, "multistep_planner": multi_rep}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(full, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
