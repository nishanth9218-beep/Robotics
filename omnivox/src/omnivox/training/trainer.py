from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader

from omnivox.config import OmniVoxConfig, select_device
from omnivox.data.datasets import IDDUnstructuredDataset, Occ3DNuScenesDataset
from omnivox.data.taxonomy import build_class_weight_tensor
from omnivox.losses.occupancy_loss import OmniVoxCriterion
from omnivox.models.omnivox_net import OmniVoxNet


@dataclass
class TrainStageResult:
    stage: str
    epochs: int
    final_loss: float
    final_miou: float
    final_min_ade: float
    final_unstructured_recall: float
    checkpoint_path: str


def run_training_stage(
    model: OmniVoxNet,
    cfg: OmniVoxConfig,
    stage_yaml: str | Path,
    checkpoint_out: str | Path,
    max_epochs_override: int | None = None,
    max_batches_per_epoch: int | None = None,
    device: torch.device | None = None,
) -> TrainStageResult:
    """Runs either Stage 1 (Occ3D-nuScenes pretrain) or Stage 2 (IDD unstructured fine-tuning)."""
    with open(stage_yaml, "r", encoding="utf-8") as f:
        stage_cfg: dict[str, Any] = yaml.safe_load(f)

    tcfg = stage_cfg["training"]
    dcfg = stage_cfg["dataset"]
    lcfg = stage_cfg["losses"]
    stage_name = str(tcfg["stage"])
    epochs = int(max_epochs_override or tcfg["epochs"])
    batch_size = int(tcfg["batch_size"])
    lr = float(tcfg["learning_rate"])
    freeze_backbone_epochs = int(tcfg.get("freeze_backbone_epochs", 0))

    if device is None:
        device = select_device()
    model = model.to(device)

    is_idd = "idd" in stage_name.lower()
    if is_idd:
        dataset = IDDUnstructuredDataset(
            cfg,
            root_dir=dcfg["root_dir"],
            num_synthetic=int(dcfg.get("synthetic_num_samples", 48)),
            seed=int(tcfg.get("seed", 108)),
        )
    else:
        dataset = Occ3DNuScenesDataset(
            cfg,
            root_dir=dcfg["root_dir"],
            num_synthetic=int(dcfg.get("synthetic_num_samples", 64)),
            seed=int(tcfg.get("seed", 42)),
        )

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    class_weights = build_class_weight_tensor(stage_cfg.get("class_weights"), device=device)

    criterion = OmniVoxCriterion(
        class_weights=class_weights,
        focal_gamma=float(lcfg.get("focal_gamma", 2.0)),
        focal_weight=float(lcfg.get("focal_weight", 1.0)),
        lovasz_weight=float(lcfg.get("lovasz_weight", 1.5)),
        trajectory_weight=float(lcfg.get("trajectory_weight", 1.0)),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=float(tcfg.get("weight_decay", 1e-2))
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    last_metrics = {
        "loss": 0.0,
        "mIoU": 0.0,
        "minADE": 0.0,
        "unstructured_recall": 0.0,
    }

    for epoch in range(epochs):
        freeze_bb = epoch < freeze_backbone_epochs
        for p in model.backbone.parameters():
            p.requires_grad = not freeze_bb

        model.train()
        agg = {"loss": 0.0, "mIoU": 0.0, "minADE": 0.0, "unstructured_recall": 0.0}
        steps = 0

        for b_idx, batch in enumerate(loader):
            if max_batches_per_epoch is not None and b_idx >= max_batches_per_epoch:
                break
            images = batch["images"].to(device)
            ego2feat = batch["ego2feat"].to(device)
            ego_state = batch["ego_state"].to(device)
            occ_gt = batch["occ_gt"].to(device)
            flow_gt = batch["flow_gt"].to(device)
            traj_gt = batch["traj_gt"].to(device)

            optimizer.zero_grad(set_to_none=True)
            out = model(images, ego2feat, ego_state)
            loss, metrics = criterion(out, occ_gt, flow_gt, traj_gt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg.get("grad_clip_norm", 5.0)))
            optimizer.step()

            for k in agg:
                agg[k] += metrics[k]
            steps += 1

        scheduler.step()
        if steps > 0:
            last_metrics = {k: v / steps for k, v in agg.items()}

    ckpt_path = Path(checkpoint_out)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "stage": stage_name, "metrics": last_metrics}, ckpt_path)

    return TrainStageResult(
        stage=stage_name,
        epochs=epochs,
        final_loss=last_metrics["loss"],
        final_miou=last_metrics["mIoU"],
        final_min_ade=last_metrics["minADE"],
        final_unstructured_recall=last_metrics["unstructured_recall"],
        checkpoint_path=str(ckpt_path),
    )
