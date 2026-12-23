from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiModalTrajectoryHead(nn.Module):
    """
    Predicts M=6 diverse future trajectory modes over horizon T steps from BEV occupancy context
    and current ego kinematics (speed, yaw_rate, accel, steer).
    """

    def __init__(
        self,
        bev_channels: int = 64,
        ego_state_dim: int = 4,
        embed_dim: int = 128,
        num_modes: int = 6,
        horizon_steps: int = 6,
    ) -> None:
        super().__init__()
        self.num_modes = num_modes
        self.horizon_steps = horizon_steps

        # Multi-region spatial pooling on BEV (4x4 grid -> captures ego corridor & adjacent lanes)
        self.bev_proj = nn.Sequential(
            nn.Conv2d(bev_channels, embed_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.spatial_fc = nn.Sequential(
            nn.Linear(embed_dim * 16, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(inplace=True),
        )
        self.ego_fc = nn.Sequential(
            nn.Linear(ego_state_dim, embed_dim // 2),
            nn.SiLU(inplace=True),
            nn.Linear(embed_dim // 2, embed_dim),
        )
        self.mode_queries = nn.Parameter(torch.randn(num_modes, embed_dim) * 0.02)
        self.context_fuse = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(inplace=True),
        )
        self.traj_mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.SiLU(inplace=True),
            nn.Linear(embed_dim, horizon_steps * 2),
        )
        self.score_mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.SiLU(inplace=True),
            nn.Linear(embed_dim // 2, 1),
        )

    def forward(
        self, bev_feat: torch.Tensor, ego_state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            bev_feat: (B, C, Y, X)
            ego_state: (B, 4) [vx, yaw_rate, accel, steer]
        Returns:
            trajectories: (B, M, T, 2) ego-frame waypoints (x, y) in meters
            mode_logits: (B, M) unnormalized mode confidence logits
        """
        B = bev_feat.shape[0]
        spatial = self.bev_proj(bev_feat).flatten(1)
        scene_ctx = self.spatial_fc(spatial) + self.ego_fc(ego_state)  # (B, E)

        scene_exp = scene_ctx.unsqueeze(1).expand(B, self.num_modes, -1)
        modes_exp = self.mode_queries.unsqueeze(0).expand(B, -1, -1)
        fused = self.context_fuse(torch.cat([scene_exp, modes_exp], dim=-1))

        # Predict cumulative deltas (dx, dy) to guarantee smooth forward motion priors
        deltas = self.traj_mlp(fused).reshape(B, self.num_modes, self.horizon_steps, 2)
        trajectories = torch.cumsum(deltas, dim=2)
        mode_logits = self.score_mlp(fused).squeeze(-1)
        return trajectories, mode_logits
