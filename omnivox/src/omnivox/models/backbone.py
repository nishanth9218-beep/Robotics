from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseSeparableConv2d(nn.Module):
    """TensorRT-friendly depthwise-separable 2D conv block."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn1(self.dw(x)))
        x = self.act(self.bn2(self.pw(x)))
        return x


class SurroundImageBackbone(nn.Module):
    """
    Lightweight multi-camera 2D backbone + 2-scale FPN outputting stride-8 feature maps.
    Designed for TensorRT FP16/INT8 execution across 6 surround cameras at <10ms on Jetson Orin.
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 32,
        feat_channels: int = 64,
        downsample_stride: int = 8,
    ) -> None:
        super().__init__()
        if downsample_stride not in (4, 8):
            raise ValueError(f"Only downsample_stride in (4, 8) is supported, got {downsample_stride}")

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
        )
        # Stride 2 -> Stride 4
        self.stage1 = nn.Sequential(
            DepthwiseSeparableConv2d(c1, c1, stride=1),
            DepthwiseSeparableConv2d(c1, c2, stride=2),
        )
        # Stride 4 -> Stride 8 (or keep stride 4 when downsample_stride == 4)
        self.stage2 = nn.Sequential(
            DepthwiseSeparableConv2d(c2, c2, stride=1),
            DepthwiseSeparableConv2d(c2, c3, stride=2 if downsample_stride == 8 else 1),
        )
        # Stride 8 -> Stride 16 context branch
        self.stage3 = nn.Sequential(
            DepthwiseSeparableConv2d(c3, c3, stride=2),
            DepthwiseSeparableConv2d(c3, c3, stride=1),
        )

        # Lightweight FPN fusion at stride 8
        self.lat2 = nn.Conv2d(c3, feat_channels, kernel_size=1, bias=False)
        self.lat3 = nn.Conv2d(c3, feat_channels, kernel_size=1, bias=False)
        self.fuse = nn.Sequential(
            nn.Conv2d(feat_channels, feat_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(feat_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Args:
            images: (B, N_cam, 3, H, W)
        Returns:
            feats: (B, N_cam, feat_channels, H // 8, W // 8)
        """
        B, N_cam, C, H, W = images.shape
        x = images.reshape(B * N_cam, C, H, W)
        x = self.stem(x)
        x = self.stage1(x)
        f8 = self.stage2(x)
        f16 = self.stage3(f8)

        p8 = self.lat2(f8) + F.interpolate(
            self.lat3(f16), size=f8.shape[-2:], mode="bilinear", align_corners=False
        )
        out = self.fuse(p8)
        _, Cf, Hf, Wf = out.shape
        return out.reshape(B, N_cam, Cf, Hf, Wf)
