#!/usr/bin/env python3
"""Runs closed-loop adversarial cut-in verification with live 6-cam perception + MPC."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from omnivox.config import OmniVoxConfig, select_device
from omnivox.models.omnivox_net import OmniVoxNet
from omnivox.planning.mpc_controller import MPCConfig
from omnivox.sim.cutin_env import AdversarialCutInEnv
from omnivox.training.trainer import run_training_stage


def main() -> None:
    parser = argparse.ArgumentParser(description="Closed-loop adversarial cut-in safety verifier.")
    parser.add_argument("--model-cfg", default="configs/model_mac_mvp.yaml")
    parser.add_argument("--mpc-cfg", default="configs/mpc_safety.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/stage2_idd_finetuned.pt")
    parser.add_argument("--report-out", default="reports/closed_loop_safety.json")
    args = parser.parse_args()

    device = select_device()
    cfg = OmniVoxConfig.from_yaml(args.model_cfg)
    mpc_cfg = MPCConfig.from_yaml(args.mpc_cfg)
    model = OmniVoxNet(cfg).to(device)

    ckpt_path = Path(args.checkpoint)
    if ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        print(f"[Verifier] Loaded checkpoint: {ckpt_path}")
    else:
        print("[Verifier] No checkpoint found; running quick 3-epoch IDD calibration first...")
        run_training_stage(
            model=model,
            cfg=cfg,
            stage_yaml="configs/finetune_idd_unstructured.yaml",
            checkpoint_out=ckpt_path,
            max_epochs_override=3,
            max_batches_per_epoch=8,
            device=device,
        )

    env = AdversarialCutInEnv(cfg, mpc_cfg=mpc_cfg)
    results = []
    for scenario in env.SCENARIOS:
        res = env.run_episode(model, scenario, device=device)
        results.append(asdict(res))
        status = "PASS" if res.passed else "FAIL"
        print(
            f"[{status}] {res.scenario:<30s} collisions={res.collisions} "
            f"min_clearance={res.min_clearance_m:.2f}m final_x={res.final_ego_x:.1f}m "
            f"perc={res.avg_perception_ms:.1f}ms mpc={res.avg_mpc_ms:.1f}ms"
        )

    report_path = Path(args.report_out)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")

    total_collisions = sum(r["collisions"] for r in results)
    if total_collisions > 0:
        raise SystemExit(f"Verification FAILED with {total_collisions} total collisions.")
    print(f"[Verifier] ALL {len(results)} ADVERSARIAL SCENARIOS PASSED (0 collisions).")


if __name__ == "__main__":
    main()
