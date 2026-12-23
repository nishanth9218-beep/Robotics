#!/usr/bin/env python3
"""Two-stage training CLI: Occ3D-nuScenes pretraining + IDD unstructured Indian road fine-tuning."""

from __future__ import annotations

import argparse
from pathlib import Path

from omnivox.config import OmniVoxConfig, select_device
from omnivox.models.omnivox_net import OmniVoxNet
from omnivox.training.trainer import run_training_stage


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and fine-tune OmniVoxNet.")
    parser.add_argument("--model-cfg", default="configs/model_mac_mvp.yaml")
    parser.add_argument("--pretrain-cfg", default="configs/train_occ3d_nuscenes.yaml")
    parser.add_argument("--finetune-cfg", default="configs/finetune_idd_unstructured.yaml")
    parser.add_argument("--epochs", type=int, default=4, help="Epochs per stage for MVP runs")
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--out-dir", default="checkpoints")
    args = parser.parse_args()

    device = select_device()
    cfg = OmniVoxConfig.from_yaml(args.model_cfg)
    model = OmniVoxNet(cfg)
    out_dir = Path(args.out_dir)

    print(f"[OmniVox] Training on device={device}")
    s1 = run_training_stage(
        model=model,
        cfg=cfg,
        stage_yaml=args.pretrain_cfg,
        checkpoint_out=out_dir / "stage1_occ3d.pt",
        max_epochs_override=args.epochs,
        max_batches_per_epoch=args.max_batches,
        device=device,
    )
    print(
        f"[Stage 1: {s1.stage}] loss={s1.final_loss:.4f} "
        f"mIoU={s1.final_miou:.4f} minADE={s1.final_min_ade:.3f}m -> {s1.checkpoint_path}"
    )

    s2 = run_training_stage(
        model=model,
        cfg=cfg,
        stage_yaml=args.finetune_cfg,
        checkpoint_out=out_dir / "stage2_idd_finetuned.pt",
        max_epochs_override=args.epochs,
        max_batches_per_epoch=args.max_batches,
        device=device,
    )
    print(
        f"[Stage 2: {s2.stage}] loss={s2.final_loss:.4f} "
        f"mIoU={s2.final_miou:.4f} edge_recall={s2.final_unstructured_recall:.4f} "
        f"minADE={s2.final_min_ade:.3f}m -> {s2.checkpoint_path}"
    )


if __name__ == "__main__":
    main()
