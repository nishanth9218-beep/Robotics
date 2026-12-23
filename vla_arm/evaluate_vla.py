"""Closed-loop MuJoCo evaluation of the trained PointCloudVLA policy.

Evaluates across three sim-to-real test regimes:
1. Nominal lighting + seen irregular shapes
2. Randomized / extreme lighting + seen irregular shapes
3. Unseen irregular shapes + randomized / extreme lighting
"""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Dict, List

import numpy as np
from PIL import Image
import torch

from .env import VLAManipulationEnv
from .model import LanguageTokenizer, PointCloudVLA, TemporalEnsembler
from .train_vla import select_device


class VLAPolicyRunner:
    """Wraps a trained PointCloudVLA checkpoint for closed-loop control."""

    def __init__(
        self,
        checkpoint_path: pathlib.Path,
        device_str: str = "auto",
        exec_horizon: int = 4,
    ) -> None:
        self.device = select_device(device_str)
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        chunk_size = int(ckpt.get("chunk_size", 12))
        self.exec_horizon = max(1, min(exec_horizon, chunk_size))
        self.model = PointCloudVLA(chunk_size=chunk_size).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()
        self.tokenizer = LanguageTokenizer()
        self._cached_chunk: np.ndarray | None = None
        self._chunk_idx: int = 0

    def reset(self) -> None:
        self._cached_chunk = None
        self._chunk_idx = 0

    @torch.no_grad()
    def act(self, obs) -> np.ndarray:
        # Commit 6 steps through final descent so chunks carry all the way to z_grasp
        ee_z = float(obs.proprio[8])
        grip = float(obs.proprio[15])
        active_horizon = 6 if (ee_z < 0.095 and grip > 0.4) else self.exec_horizon

        if self._cached_chunk is None or self._chunk_idx >= active_horizon:
            oh = torch.from_numpy(obs.overhead_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0).unsqueeze(0).to(self.device)
            wr = torch.from_numpy(obs.wrist_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0).unsqueeze(0).to(self.device)
            pcd = torch.from_numpy(obs.pointcloud[:256].astype(np.float32)).unsqueeze(0).to(self.device)
            prop = torch.from_numpy(obs.proprio.astype(np.float32)).unsqueeze(0).to(self.device)
            lids, lmask = self.tokenizer.encode_batch([obs.instruction], self.device)

            out = self.model(oh, wr, pcd, prop, lids, lmask, action_chunk=None)
            self._cached_chunk = out["actions"][0].cpu().numpy()
            self._chunk_idx = 0

        act = self._cached_chunk[self._chunk_idx]
        self._chunk_idx += 1
        return act


def evaluate_suite(
    checkpoint_path: pathlib.Path,
    episodes_per_regime: int = 10,
    max_steps: int = 85,
    save_dir: pathlib.Path = pathlib.Path("vla_arm/eval_outputs"),
    seed: int = 777,
    device_str: str = "auto",
) -> Dict[str, object]:
    """Run closed-loop evaluations across nominal, extreme-lighting, and unseen regimes."""
    save_dir.mkdir(parents=True, exist_ok=True)
    runner = VLAPolicyRunner(checkpoint_path, device_str=device_str)

    regimes = [
        ("nominal_seen", False, False, False),
        ("extreme_lighting_seen", True, True, False),
        ("extreme_lighting_unseen", True, True, True),
    ]

    report: Dict[str, object] = {}
    for regime_name, rand_light, ext_light, unseen_shapes in regimes:
        results: List[Dict[str, object]] = []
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
                runner.reset()

                frames_to_save = []
                for step in range(max_steps):
                    if ep == 0 and step in (0, 20, 42, max_steps - 1):
                        frames_to_save.append((step, obs.overhead_rgb.copy()))
                    action = runner.act(obs)
                    obs = env.step_ee_action(action)

                metrics = env.measure_success()
                metrics["instruction"] = obs.instruction
                metrics["lighting_preset"] = env.rand_snap.preset
                results.append(metrics)

                if ep == 0 and frames_to_save:
                    frames_to_save.append((max_steps, obs.overhead_rgb.copy()))
                    strip = np.concatenate([f for _, f in frames_to_save], axis=1)
                    Image.fromarray(strip).save(save_dir / f"{regime_name}_ep0_strip.png")

        n_succ = sum(1 for r in results if r["success"])
        n_pick = sum(1 for r in results if r["picked_up"])
        avg_dist = float(np.mean([r["dist_to_bin_m"] for r in results]))
        report[regime_name] = {
            "episodes": episodes_per_regime,
            "success_rate": n_succ / max(episodes_per_regime, 1),
            "pickup_rate": n_pick / max(episodes_per_regime, 1),
            "mean_dist_to_bin_m": avg_dist,
            "details": results,
        }
        print(
            f"[evaluate_vla] {regime_name}: "
            f"success={n_succ}/{episodes_per_regime} ({100*n_succ/episodes_per_regime:.1f}%), "
            f"picked={n_pick}/{episodes_per_regime}, mean_dist={avg_dist:.3f}m"
        )

    out_json = save_dir / "eval_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained PointCloudVLA policy.")
    parser.add_argument("--ckpt", type=pathlib.Path, default=pathlib.Path("vla_arm/checkpoints/vla_best.pt"))
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("vla_arm/eval_outputs"))
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()
    evaluate_suite(
        checkpoint_path=args.ckpt,
        episodes_per_regime=args.episodes,
        save_dir=args.out_dir,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
