from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from omnivox.config import VoxelGridSpec
from omnivox.data.taxonomy import CLASS_COLORS


@dataclass
class SceneActor:
    """3D obstacle/actor in ego-centric coordinates (+X forward, +Y left, +Z up)."""

    x: float
    y: float
    z: float
    length: float
    width: float
    height: float
    yaw: float
    vx: float
    vy: float
    class_id: int


def build_surround_ego2feat(
    image_height: int = 256,
    image_width: int = 704,
    stride: int = 8,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """
    Constructs (6, 4, 4) ego-to-feature-pixel projection matrices for a 6-camera surround rig.

    Ego coordinate frame: +X forward, +Y left, +Z up.
    Camera optical frame: +X_c right, +Y_c down, +Z_c forward.
    """
    # (name, yaw_deg around +Z ego, mount_x, mount_y, mount_z, fov_h_deg)
    cam_specs = [
        ("CAM_FRONT", 0.0, 1.5, 0.0, 1.55, 70.0),
        ("CAM_FRONT_RIGHT", -55.0, 1.3, -0.5, 1.55, 70.0),
        ("CAM_FRONT_LEFT", 55.0, 1.3, 0.5, 1.55, 70.0),
        ("CAM_BACK", 180.0, -1.6, 0.0, 1.55, 110.0),
        ("CAM_BACK_LEFT", 115.0, -0.4, 0.6, 1.55, 70.0),
        ("CAM_BACK_RIGHT", -115.0, -0.4, -0.6, 1.55, 70.0),
    ]

    Wf = float(image_width // stride)
    Hf = float(image_height // stride)
    mats = []

    for _, yaw_deg, tx, ty, tz, fov_deg in cam_specs:
        yaw = math.radians(yaw_deg)
        c, s = math.cos(yaw), math.sin(yaw)

        # Camera axes expressed in ego frame:
        # cam_forward (Z_c) = (cos(yaw), sin(yaw), 0)
        # cam_right   (X_c) = (sin(yaw), -cos(yaw), 0)
        # cam_down    (Y_c) = (0, 0, -1)
        R_ego2cam = np.array(
            [
                [s, -c, 0.0],
                [0.0, 0.0, -1.0],
                [c, s, 0.0],
            ],
            dtype=np.float32,
        )
        t_cam = -R_ego2cam @ np.array([tx, ty, tz], dtype=np.float32)

        extrinsic = np.eye(4, dtype=np.float32)
        extrinsic[:3, :3] = R_ego2cam
        extrinsic[:3, 3] = t_cam

        fx = (Wf * 0.5) / math.tan(math.radians(fov_deg) * 0.5)
        fy = fx * (Hf / max(Wf * 0.36, 1.0)) * 0.9 + fx * 0.1
        cx = (Wf - 1.0) * 0.5
        cy = (Hf - 1.0) * 0.5

        K = np.eye(4, dtype=np.float32)
        K[0, 0] = fx
        K[1, 1] = fy
        K[0, 2] = cx
        K[1, 2] = cy

        mats.append(K @ extrinsic)

    return torch.from_numpy(np.stack(mats, axis=0)).to(device)


def render_surround_cameras_from_scene(
    actors: list[SceneActor],
    ego2feat: torch.Tensor,
    image_height: int = 256,
    image_width: int = 704,
    stride: int = 8,
    unmarked_road: bool = False,
    dust_glare: float = 0.0,
    rng: np.random.Generator | None = None,
) -> torch.Tensor:
    """
    Renders 6 geometrically consistent RGB camera views (6, 3, H, W) from 3D SceneActors.
    Uses pinhole projection at feature/render resolution and bilinear upsampling so
    both synthetic training and closed-loop simulation feed real visual projections to OmniVoxNet.
    """
    if rng is None:
        rng = np.random.default_rng(0)

    # Render at 2x feature resolution for crisp edges + fast CPU/MPS runtime, then resize to (H, W)
    rh = max(image_height // 4, 32)
    rw = max(image_width // 4, 64)
    scale_x = rw / float(image_width // stride)
    scale_y = rh / float(image_height // stride)

    ego2img = ego2feat.detach().cpu().numpy().copy()
    ego2img[:, 0, :] *= scale_x
    ego2img[:, 1, :] *= scale_y

    # Horizon at middle row: sky top half, road bottom half
    imgs = np.zeros((6, 3, rh, rw), dtype=np.float32)
    sky_color = np.array([0.52, 0.66, 0.82], dtype=np.float32)[:, None, None]
    road_color = (
        np.array([0.38, 0.33, 0.27], dtype=np.float32)[:, None, None]
        if unmarked_road
        else np.array([0.22, 0.23, 0.25], dtype=np.float32)[:, None, None]
    )
    imgs[:, :, : rh // 2, :] = sky_color
    imgs[:, :, rh // 2 :, :] = road_color

    if not unmarked_road:
        # Add structured lane markings on front/back cameras
        imgs[0, :, rh // 2 + 4 :, rw // 2 - 2 : rw // 2 + 2] = 0.88
        imgs[3, :, rh // 2 + 4 :, rw // 2 - 2 : rw // 2 + 2] = 0.88

    # Z-buffer per camera for proper occlusion
    depth_buf = np.full((6, rh, rw), 1e4, dtype=np.float32)

    # Sort actors far-to-near and rasterize projected bounding boxes
    for actor in actors:
        corners_local = np.array(
            [
                [-actor.length * 0.5, -actor.width * 0.5, 0.0],
                [actor.length * 0.5, -actor.width * 0.5, 0.0],
                [actor.length * 0.5, actor.width * 0.5, 0.0],
                [-actor.length * 0.5, actor.width * 0.5, 0.0],
                [-actor.length * 0.5, -actor.width * 0.5, actor.height],
                [actor.length * 0.5, -actor.width * 0.5, actor.height],
                [actor.length * 0.5, actor.width * 0.5, actor.height],
                [-actor.length * 0.5, actor.width * 0.5, actor.height],
            ],
            dtype=np.float32,
        )
        cy, sy = math.cos(actor.yaw), math.sin(actor.yaw)
        rot = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        corners_ego = corners_local @ rot.T + np.array([actor.x, actor.y, actor.z], dtype=np.float32)
        corners_h = np.concatenate([corners_ego, np.ones((8, 1), dtype=np.float32)], axis=1)

        color = np.array(CLASS_COLORS.get(actor.class_id, (0.8, 0.8, 0.8)), dtype=np.float32)

        for cam in range(6):
            proj = corners_h @ ego2img[cam, :3, :].T  # (8, 3)
            d = proj[:, 2]
            if np.all(d <= 0.5):
                continue
            valid = d > 0.5
            u = proj[valid, 0] / d[valid]
            v = proj[valid, 1] / d[valid]
            u0 = int(max(0, math.floor(float(u.min()))))
            u1 = int(min(rw - 1, math.ceil(float(u.max()))))
            v0 = int(max(0, math.floor(float(v.min()))))
            v1 = int(min(rh - 1, math.ceil(float(v.max()))))
            if u1 <= u0 or v1 <= v0:
                continue
            mean_d = float(d[valid].mean())
            mask = mean_d < depth_buf[cam, v0 : v1 + 1, u0 : u1 + 1]
            depth_buf[cam, v0 : v1 + 1, u0 : u1 + 1][mask] = mean_d
            for ch in range(3):
                patch = imgs[cam, ch, v0 : v1 + 1, u0 : u1 + 1]
                patch[mask] = color[ch]

    if dust_glare > 0.0:
        haze = np.array([0.85, 0.78, 0.65], dtype=np.float32)[:, None, None]
        imgs = (1.0 - dust_glare) * imgs + dust_glare * haze
        imgs += rng.normal(0.0, 0.025 * dust_glare, size=imgs.shape).astype(np.float32)
        imgs = np.clip(imgs, 0.0, 1.0)

    t = torch.from_numpy(imgs)
    t = torch.nn.functional.interpolate(
        t, size=(image_height, image_width), mode="bilinear", align_corners=False
    )
    return t


def voxelize_scene_gt(
    actors: list[SceneActor],
    grid: VoxelGridSpec,
    unmarked_road: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Rasterizes SceneActors + road surface into ground-truth 3D semantic occupancy (Z, Y, X)
    and BEV velocity flow (2, Y, X).
    """
    occ = torch.zeros((grid.nz, grid.ny, grid.nx), dtype=torch.long)
    flow = torch.zeros((2, grid.ny, grid.nx), dtype=torch.float32)

    xs = grid.x_min + (torch.arange(grid.nx, dtype=torch.float32) + 0.5) * grid.dx
    ys = grid.y_min + (torch.arange(grid.ny, dtype=torch.float32) + 0.5) * grid.dy
    zs = grid.z_min + (torch.arange(grid.nz, dtype=torch.float32) + 0.5) * grid.dz

    # Ground plane at z <= 0.2m
    ground_z_mask = zs <= 0.2
    if ground_z_mask.any():
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        road_mask = torch.abs(yy) <= 6.5
        edge_mask = (torch.abs(yy) > 6.5) & (torch.abs(yy) <= 10.5)
        for zi in torch.where(ground_z_mask)[0].tolist():
            occ[zi][road_mask] = 11  # driveable_surface
            occ[zi][edge_mask] = 12 if unmarked_road else 13  # unmarked_road_edge vs sidewalk

    yy_grid, xx_grid = torch.meshgrid(ys, xs, indexing="ij")
    for actor in actors:
        dx_a = xx_grid - actor.x
        dy_a = yy_grid - actor.y
        cy, sy = math.cos(actor.yaw), math.sin(actor.yaw)
        lx = cy * dx_a + sy * dy_a
        ly = -sy * dx_a + cy * dy_a
        bev_mask = (torch.abs(lx) <= actor.length * 0.5 + 0.2) & (
            torch.abs(ly) <= actor.width * 0.5 + 0.2
        )
        z_mask = (zs >= actor.z - 0.1) & (zs <= actor.z + actor.height + 0.1)
        if not bev_mask.any() or not z_mask.any():
            continue
        for zi in torch.where(z_mask)[0].tolist():
            occ[zi][bev_mask] = actor.class_id
        flow[0][bev_mask] = actor.vx
        flow[1][bev_mask] = actor.vy

    return occ, flow
