from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from omnivox.config import OmniVoxConfig
from omnivox.models.backbone import SurroundImageBackbone
from omnivox.models.occupancy_head import VoxelOccupancyHead
from omnivox.models.trajectory_head import MultiModalTrajectoryHead
from omnivox.ops.voxel_projection import fused_voxel_project


@dataclass
class OmniVoxOutput:
    occ_logits: torch.Tensor     # (B, num_classes, Z, Y, X)
    bev_flow: torch.Tensor       # (B, 2, Y, X)
    trajectories: torch.Tensor   # (B, M, T, 2)
    mode_logits: torch.Tensor    # (B, M)


class OmniVoxNet(nn.Module):
    """
    End-to-end 6-camera perception & planning network:
      6 RGB Cameras -> 2D FPN Backbone -> Fused CUDA 3D Voxel Projection
      -> 3D Semantic Occupancy + BEV Flow -> Multi-Modal Future Trajectories
    """

    def __init__(self, cfg: OmniVoxConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.backbone = SurroundImageBackbone(
            in_channels=3,
            base_channels=cfg.base_channels,
            feat_channels=cfg.feat_channels,
            downsample_stride=cfg.downsample_stride,
        )
        self.occupancy_head = VoxelOccupancyHead(
            in_channels=cfg.feat_channels,
            hidden_channels=cfg.voxel_hidden_channels,
            num_classes=cfg.num_classes,
            nz=cfg.voxel_grid.nz,
        )
        self.trajectory_head = MultiModalTrajectoryHead(
            bev_channels=cfg.voxel_hidden_channels,
            ego_state_dim=4,
            embed_dim=cfg.traj_embed_dim,
            num_modes=cfg.num_modes,
            horizon_steps=cfg.horizon_steps,
        )

    def forward(
        self,
        images: torch.Tensor,
        ego2feat: torch.Tensor,
        ego_state: torch.Tensor,
        use_cuda_kernel: bool = True,
    ) -> OmniVoxOutput:
        feats = self.backbone(images)
        voxel_feats = fused_voxel_project(
            feats, ego2feat, self.cfg.voxel_grid, use_cuda_kernel=use_cuda_kernel
        )
        occ_logits, bev_flow, bev_feat = self.occupancy_head(voxel_feats)
        trajectories, mode_logits = self.trajectory_head(bev_feat, ego_state)
        return OmniVoxOutput(
            occ_logits=occ_logits,
            bev_flow=bev_flow,
            trajectories=trajectories,
            mode_logits=mode_logits,
        )
