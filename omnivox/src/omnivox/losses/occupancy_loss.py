from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from omnivox.data.taxonomy import UNSTRUCTURED_EDGE_CASE_IDS
from omnivox.models.omnivox_net import OmniVoxOutput


def _lovasz_grad(gt_sorted: torch.Tensor) -> torch.Tensor:
    p = len(gt_sorted)
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1 - gt_sorted).float().cumsum(0)
    jaccard = 1.0 - intersection / union.clamp(min=1e-6)
    if p > 1:
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard


class LovaszSoftmax3DLoss(nn.Module):
    """Differentiable Lovasz-Softmax loss directly optimizing 3D semantic mIoU."""

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=1)  # (B, K, Z, Y, X)
        K = probs.shape[1]
        probs_flat = probs.permute(0, 2, 3, 4, 1).reshape(-1, K)
        labels_flat = labels.reshape(-1)

        # Preserve 100% of occupied/ground voxels and subsample free-space for fast CPU/GPU sorting
        if labels_flat.numel() > 16384:
            fg_idx = torch.nonzero(labels_flat > 0, as_tuple=False).squeeze(-1)
            bg_idx = torch.nonzero(labels_flat == 0, as_tuple=False).squeeze(-1)
            if bg_idx.numel() > 4096:
                perm_bg = torch.randperm(bg_idx.numel(), device=bg_idx.device)[:4096]
                bg_idx = bg_idx[perm_bg]
            keep = torch.cat([fg_idx, bg_idx], dim=0)
            probs_flat = probs_flat[keep]
            labels_flat = labels_flat[keep]

        losses = []
        for c in range(K):
            fg = (labels_flat == c).float()
            if fg.sum() == 0:
                continue
            errors = (fg - probs_flat[:, c]).abs()
            errors_sorted, perm = torch.sort(errors, descending=True)
            fg_sorted = fg[perm]
            losses.append(torch.dot(errors_sorted, _lovasz_grad(fg_sorted)))
        if not losses:
            return logits.sum() * 0.0
        return torch.stack(losses).mean()


class OmniVoxCriterion(nn.Module):
    """
    Combined loss for 3D semantic occupancy, dynamic BEV velocity flow, and
    multi-modal winner-takes-all trajectory prediction.
    """

    def __init__(
        self,
        class_weights: torch.Tensor | None = None,
        focal_gamma: float = 2.0,
        focal_weight: float = 1.0,
        lovasz_weight: float = 1.5,
        flow_weight: float = 0.25,
        trajectory_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.register_buffer("class_weights", class_weights)
        self.focal_gamma = focal_gamma
        self.focal_weight = focal_weight
        self.lovasz_weight = lovasz_weight
        self.flow_weight = flow_weight
        self.trajectory_weight = trajectory_weight
        self.lovasz = LovaszSoftmax3DLoss()

    def forward(
        self,
        out: OmniVoxOutput,
        occ_gt: torch.Tensor,
        flow_gt: torch.Tensor,
        traj_gt: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        # 1. Weighted Focal Loss on 3D voxels
        ce = F.cross_entropy(
            out.occ_logits,
            occ_gt,
            weight=self.class_weights,
            reduction="none",
        )
        pt = torch.exp(-ce)
        focal = ((1.0 - pt) ** self.focal_gamma * ce).mean()

        # 2. Lovasz-Softmax mIoU loss
        lovasz = self.lovasz(out.occ_logits, occ_gt)

        # 3. BEV dynamic flow Smooth-L1 loss on occupied surface pixels
        moving_mask = (flow_gt.abs().sum(dim=1, keepdim=True) > 0.05).float()
        flow_loss = F.smooth_l1_loss(out.bev_flow * moving_mask, flow_gt * moving_mask)

        # 4. Winner-Takes-All multi-modal trajectory loss (minADE + mode CE)
        # traj_gt: (B, T, 2), trajectories: (B, M, T, 2)
        gt_exp = traj_gt.unsqueeze(1)
        dists = torch.linalg.norm(out.trajectories - gt_exp, dim=-1)  # (B, M, T)
        ade_per_mode = dists.mean(dim=-1)  # (B, M)
        best_mode = ade_per_mode.argmin(dim=-1)  # (B,)
        b_idx = torch.arange(traj_gt.shape[0], device=traj_gt.device)
        wta_ade = ade_per_mode[b_idx, best_mode].mean()
        wta_fde = dists[b_idx, best_mode, -1].mean()
        mode_ce = F.cross_entropy(out.mode_logits, best_mode)
        traj_loss = wta_ade + 0.5 * wta_fde + 0.25 * mode_ce

        total = (
            self.focal_weight * focal
            + self.lovasz_weight * lovasz
            + self.flow_weight * flow_loss
            + self.trajectory_weight * traj_loss
        )

        with torch.no_grad():
            pred_cls = out.occ_logits.argmax(dim=1)
            miou = compute_semantic_miou(pred_cls, occ_gt, out.occ_logits.shape[1])
            edge_recall = compute_class_subset_recall(
                pred_cls, occ_gt, UNSTRUCTURED_EDGE_CASE_IDS
            )

        metrics = {
            "loss": float(total.item()),
            "focal": float(focal.item()),
            "lovasz": float(lovasz.item()),
            "traj_loss": float(traj_loss.item()),
            "minADE": float(wta_ade.item()),
            "minFDE": float(wta_fde.item()),
            "mIoU": miou,
            "unstructured_recall": edge_recall,
        }
        return total, metrics


def compute_semantic_miou(pred: torch.Tensor, target: torch.Tensor, num_classes: int) -> float:
    ious = []
    for c in range(1, num_classes):  # exclude free class 0
        p = pred == c
        t = target == c
        union = (p | t).sum().item()
        if union == 0:
            continue
        inter = (p & t).sum().item()
        ious.append(inter / union)
    return float(sum(ious) / max(len(ious), 1))


def compute_class_subset_recall(
    pred: torch.Tensor, target: torch.Tensor, class_ids: tuple[int, ...]
) -> float:
    tp = 0
    fn = 0
    for cid in class_ids:
        t = target == cid
        p = pred == cid
        tp += int((p & t).sum().item())
        fn += int((~p & t).sum().item())
    if tp + fn == 0:
        return 1.0
    return float(tp / (tp + fn))
