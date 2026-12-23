from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import yaml


@dataclass(frozen=True)
class VoxelGridSpec:
    """3D ego-centric voxel grid geometry."""

    x_range: tuple[float, float] = (-40.0, 40.0)
    y_range: tuple[float, float] = (-40.0, 40.0)
    z_range: tuple[float, float] = (-1.0, 5.4)
    nx: int = 100
    ny: int = 100
    nz: int = 8
    min_depth: float = 0.5

    @property
    def x_min(self) -> float:
        return float(self.x_range[0])

    @property
    def x_max(self) -> float:
        return float(self.x_range[1])

    @property
    def y_min(self) -> float:
        return float(self.y_range[0])

    @property
    def y_max(self) -> float:
        return float(self.y_range[1])

    @property
    def z_min(self) -> float:
        return float(self.z_range[0])

    @property
    def z_max(self) -> float:
        return float(self.z_range[1])

    @property
    def dx(self) -> float:
        return (self.x_max - self.x_min) / float(self.nx)

    @property
    def dy(self) -> float:
        return (self.y_max - self.y_min) / float(self.ny)

    @property
    def dz(self) -> float:
        return (self.z_max - self.z_min) / float(self.nz)

    def voxel_centers(
        self, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32
    ) -> torch.Tensor:
        """Returns (Z, Y, X, 3) ego-frame metric coordinates of voxel centers."""
        xs = self.x_min + (torch.arange(self.nx, device=device, dtype=dtype) + 0.5) * self.dx
        ys = self.y_min + (torch.arange(self.ny, device=device, dtype=dtype) + 0.5) * self.dy
        zs = self.z_min + (torch.arange(self.nz, device=device, dtype=dtype) + 0.5) * self.dz
        zz, yy, xx = torch.meshgrid(zs, ys, xs, indexing="ij")
        return torch.stack([xx, yy, zz], dim=-1)


@dataclass
class OmniVoxConfig:
    """Top-level configuration parsed from YAML."""

    num_cameras: int = 6
    camera_names: list[str] = field(
        default_factory=lambda: [
            "CAM_FRONT",
            "CAM_FRONT_RIGHT",
            "CAM_FRONT_LEFT",
            "CAM_BACK",
            "CAM_BACK_LEFT",
            "CAM_BACK_RIGHT",
        ]
    )
    image_height: int = 256
    image_width: int = 704
    voxel_grid: VoxelGridSpec = field(default_factory=VoxelGridSpec)
    base_channels: int = 32
    feat_channels: int = 64
    downsample_stride: int = 8
    voxel_hidden_channels: int = 64
    num_classes: int = 18
    num_modes: int = 6
    horizon_steps: int = 6
    dt: float = 0.5
    traj_embed_dim: int = 128

    @classmethod
    def from_yaml(cls, path: str | Path) -> "OmniVoxConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw: dict[str, Any] = yaml.safe_load(f)
        m = raw.get("model", raw)
        vg_raw = m.get("voxel_grid", {})
        vg = VoxelGridSpec(
            x_range=tuple(vg_raw.get("x_range", (-40.0, 40.0))),
            y_range=tuple(vg_raw.get("y_range", (-40.0, 40.0))),
            z_range=tuple(vg_raw.get("z_range", (-1.0, 5.4))),
            nx=int(vg_raw.get("nx", 100)),
            ny=int(vg_raw.get("ny", 100)),
            nz=int(vg_raw.get("nz", 8)),
        )
        bb = m.get("backbone", {})
        oh = m.get("occupancy_head", {})
        th = m.get("trajectory_head", {})
        return cls(
            num_cameras=int(m.get("num_cameras", 6)),
            camera_names=list(m.get("camera_names", cls().camera_names)),
            image_height=int(m.get("image_height", 256)),
            image_width=int(m.get("image_width", 704)),
            voxel_grid=vg,
            base_channels=int(bb.get("base_channels", 32)),
            feat_channels=int(bb.get("feat_channels", 64)),
            downsample_stride=int(bb.get("downsample_stride", 8)),
            voxel_hidden_channels=int(oh.get("hidden_channels", 64)),
            num_classes=int(oh.get("num_classes", 18)),
            num_modes=int(th.get("num_modes", 6)),
            horizon_steps=int(th.get("horizon_steps", 6)),
            dt=float(th.get("dt", 0.5)),
            traj_embed_dim=int(th.get("embed_dim", 128)),
        )


def select_device(preferred: str | None = None) -> torch.device:
    """Selects CUDA -> MPS -> CPU cleanly across Jetson/Linux/macOS."""
    if preferred is not None:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
