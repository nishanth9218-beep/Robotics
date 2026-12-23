from __future__ import annotations

import torch
import torch.nn as nn


class ResidualBEVBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.conv(x))


class VoxelOccupancyHead(nn.Module):
    """
    Hybrid 3D-2D BEV occupancy decoder.

    Performs local 3D separable refinement, compresses height into BEV for fast spatial context
    propagation (avoiding heavy 3D dense convs for 30+ FPS Orin budget), and lifts BEV context
    back into 3D voxels to predict per-voxel semantic classes + BEV dynamic velocity flow.
    """

    def __init__(
        self,
        in_channels: int = 64,
        hidden_channels: int = 64,
        num_classes: int = 18,
        nz: int = 8,
    ) -> None:
        super().__init__()
        self.nz = nz
        self.hidden_channels = hidden_channels

        self.refine_3d = nn.Sequential(
            nn.Conv3d(
                in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels, bias=False
            ),
            nn.BatchNorm3d(in_channels),
            nn.SiLU(inplace=True),
            nn.Conv3d(in_channels, hidden_channels, kernel_size=1, bias=False),
            nn.BatchNorm3d(hidden_channels),
            nn.SiLU(inplace=True),
        )

        # Height collapse: (B, C * Z, Y, X) -> (B, C, Y, X)
        self.bev_compress = nn.Sequential(
            nn.Conv2d(hidden_channels * nz, hidden_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.SiLU(inplace=True),
        )
        self.bev_encoder = nn.Sequential(
            ResidualBEVBlock(hidden_channels),
            ResidualBEVBlock(hidden_channels),
        )

        # Lift BEV context back to Z slices and fuse with 3D voxel features
        self.bev_lift = nn.Conv2d(hidden_channels, hidden_channels * nz, kernel_size=1, bias=False)
        self.occ_classifier = nn.Sequential(
            nn.Conv3d(hidden_channels, hidden_channels, kernel_size=1, bias=False),
            nn.BatchNorm3d(hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv3d(hidden_channels, num_classes, kernel_size=1),
        )
        # Initialize logit priors: free-space dominant to prevent step-0 false-positive walls
        with torch.no_grad():
            bias = self.occ_classifier[-1].bias
            if bias is not None:
                bias.fill_(-2.0)
                bias[0] = 2.5
                if num_classes > 11:
                    bias[11] = 0.0
        # Dynamic BEV velocity field (vx, vy) in m/s for moving obstacles
        self.bev_flow_head = nn.Conv2d(hidden_channels, 2, kernel_size=3, padding=1)

    def forward(self, voxel_feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            voxel_feats: (B, C, Z, Y, X)
        Returns:
            occ_logits: (B, num_classes, Z, Y, X)
            bev_flow: (B, 2, Y, X)
            bev_feat: (B, hidden_channels, Y, X)
        """
        B, _, Z, Y, X = voxel_feats.shape
        v3d = self.refine_3d(voxel_feats)

        bev_in = v3d.reshape(B, self.hidden_channels * Z, Y, X)
        bev_feat = self.bev_encoder(self.bev_compress(bev_in))

        lifted = self.bev_lift(bev_feat).reshape(B, self.hidden_channels, Z, Y, X)
        fused_3d = v3d + lifted
        occ_logits = self.occ_classifier(fused_3d)
        bev_flow = self.bev_flow_head(bev_feat)
        return occ_logits, bev_flow, bev_feat
