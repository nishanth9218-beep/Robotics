"""Depth camera point-cloud processing and PyTorch 3D geometric encoder.

Converts MuJoCo RGB + metric depth frames into colored 3D world-frame point
clouds using calibrated camera intrinsics and MuJoCo->OpenCV extrinsics,
performs workspace filtering + Farthest Point Sampling (FPS), and encodes
points with a PyTorch PointNet++-style local+global geometric network.
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence, Tuple

import mujoco
import numpy as np
import torch
import torch.nn as nn


# Workspace bounding box (world frame meters) covering pick zone + sorting bins
DEFAULT_WORKSPACE_MIN = np.array([0.12, -0.45, 0.002], dtype=np.float32)
DEFAULT_WORKSPACE_MAX = np.array([0.58, 0.45, 0.22], dtype=np.float32)


def camera_intrinsics(
    model: mujoco.MjModel,
    camera_name: str,
    width: int,
    height: int,
) -> np.ndarray:
    """Compute the 3x3 pinhole intrinsic matrix K from MuJoCo cam_fovy."""
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
    if cam_id < 0:
        raise ValueError(f"Camera {camera_name!r} not found in MjModel")
    fovy_rad = float(np.deg2rad(model.cam_fovy[cam_id]))
    fy = 0.5 * height / np.tan(0.5 * fovy_rad)
    fx = fy  # Square pixels in MuJoCo Renderer
    cx = (width - 1) * 0.5
    cy = (height - 1) * 0.5
    return np.array(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def camera_extrinsics_opencv(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    camera_name: str,
) -> np.ndarray:
    """Compute 4x4 T_world_cam in OpenCV convention (+X right, +Y down, +Z forward).

    MuJoCo camera frames use +X right, +Y up, -Z forward, so:
    R_world_cam_cv = R_world_cam_mj @ diag([1, -1, -1]).
    """
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
    if cam_id < 0:
        raise ValueError(f"Camera {camera_name!r} not found in MjModel")
    pos = data.cam_xpos[cam_id].copy()
    rot_mj = data.cam_xmat[cam_id].reshape(3, 3).copy()
    rot_cv = rot_mj @ np.diag([1.0, -1.0, -1.0])
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rot_cv
    T[:3, 3] = pos
    return T


def rgbd_to_pointcloud(
    rgb: np.ndarray,
    depth: np.ndarray,
    K: np.ndarray,
    T_world_cam: np.ndarray,
    depth_min: float = 0.05,
    depth_max: float = 2.0,
    workspace_min: np.ndarray = DEFAULT_WORKSPACE_MIN,
    workspace_max: np.ndarray = DEFAULT_WORKSPACE_MAX,
) -> np.ndarray:
    """Unproject an RGB-D image into an (M, 6) [x, y, z, r, g, b] point cloud.

    Colors are normalized to [0, 1]. Points outside [depth_min, depth_max] or
    outside the workspace AABB are filtered out.
    """
    h, w = depth.shape
    u = np.arange(w, dtype=np.float64)
    v = np.arange(h, dtype=np.float64)
    uu, vv = np.meshgrid(u, v)

    z = depth.astype(np.float64)
    valid = np.isfinite(z) & (z > depth_min) & (z < depth_max)
    if not np.any(valid):
        return np.zeros((0, 6), dtype=np.float32)

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    zv = z[valid]
    xv = (uu[valid] - cx) * zv / fx
    yv = (vv[valid] - cy) * zv / fy
    pts_cam = np.stack([xv, yv, zv], axis=1)  # (M, 3)

    R = T_world_cam[:3, :3]
    t = T_world_cam[:3, 3]
    pts_world = (pts_cam @ R.T) + t[None, :]

    in_box = np.all((pts_world >= workspace_min[None, :]) & (pts_world <= workspace_max[None, :]), axis=1)
    if not np.any(in_box):
        return np.zeros((0, 6), dtype=np.float32)

    pts_world = pts_world[in_box].astype(np.float32)
    cols = (rgb[valid][in_box].astype(np.float32) / 255.0)
    return np.concatenate([pts_world, cols], axis=1)


def farthest_point_sample(
    points: np.ndarray,
    num_points: int,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Subsample or pad an (M, C) point cloud to exactly (num_points, C) via FPS."""
    m = len(points)
    if m == 0:
        c = points.shape[1] if points.ndim == 2 else 6
        return np.zeros((num_points, c), dtype=np.float32)
    if m <= num_points:
        if m == num_points:
            return points.astype(np.float32)
        if rng is None:
            idx = np.arange(num_points) % m
        else:
            extra = rng.integers(0, m, size=num_points - m)
            idx = np.concatenate([np.arange(m), extra])
        return points[idx].astype(np.float32)

    # Pre-downsample uniformly if M is very large for fast CPU FPS
    if m > num_points * 6:
        step = max(1, m // (num_points * 4))
        points = points[::step]
        m = len(points)

    xyz = points[:, :3]
    selected = np.zeros(num_points, dtype=np.int64)
    dists = np.full(m, np.inf, dtype=np.float32)
    start_idx = int(rng.integers(0, m)) if rng is not None else 0
    selected[0] = start_idx

    for i in range(1, num_points):
        last_pt = xyz[selected[i - 1]]
        d = np.sum((xyz - last_pt[None, :]) ** 2, axis=1)
        dists = np.minimum(dists, d)
        selected[i] = int(np.argmax(dists))

    return points[selected].astype(np.float32)


PICK_ZONE_MIN = np.array([0.19, -0.22, 0.002], dtype=np.float32)
PICK_ZONE_MAX = np.array([0.39, 0.22, 0.075], dtype=np.float32)


def fuse_multiview_pointcloud(
    views: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    num_points: int = 256,
    rng: Optional[np.random.Generator] = None,
    workspace_min: np.ndarray = DEFAULT_WORKSPACE_MIN,
    workspace_max: np.ndarray = DEFAULT_WORKSPACE_MAX,
) -> np.ndarray:
    """Fuse multiple (rgb, depth, K, T_world_cam) views into one (N, 6) cloud.

    Allocates ~65% of FPS budget to the tabletop pick zone so irregular items
    retain dense 3D surface geometry, and 35% to the full sorting workspace.
    """
    clouds = [
        rgbd_to_pointcloud(
            rgb=rgb,
            depth=depth,
            K=K,
            T_world_cam=T,
            workspace_min=workspace_min,
            workspace_max=workspace_max,
        )
        for rgb, depth, K, T in views
    ]
    non_empty = [c for c in clouds if len(c) > 0]
    if not non_empty:
        return np.zeros((num_points, 6), dtype=np.float32)
    merged = np.vstack(non_empty)

    in_pick = np.all(
        (merged[:, :3] >= PICK_ZONE_MIN[None, :])
        & (merged[:, :3] <= PICK_ZONE_MAX[None, :]),
        axis=1,
    )
    pick_pts = merged[in_pick]
    if len(pick_pts) >= 16:
        n_pick = int(round(num_points * 0.65))
        n_ctx = num_points - n_pick
        s_pick = farthest_point_sample(pick_pts, num_points=n_pick, rng=rng)
        s_ctx = farthest_point_sample(merged, num_points=n_ctx, rng=rng)
        return np.vstack([s_pick, s_ctx])
    return farthest_point_sample(merged, num_points=num_points, rng=rng)


def _knn_indices(xyz: torch.Tensor, k: int) -> torch.Tensor:
    """Compute k nearest neighbors for (B, N, 3) points -> (B, N, k)."""
    dist = torch.cdist(xyz, xyz, p=2)  # (B, N, N)
    _, idx = torch.topk(dist, k=min(k, xyz.shape[1]), dim=-1, largest=False)
    return idx


class PointCloudEncoder(nn.Module):
    """PyTorch 3D Point-Cloud Encoder with local EdgeConv & 3D Spatial Softmax.

    Processes (B, N, 6) RGB-XYZ point clouds in robot/world coordinates.
    When conditioned on language (lang_vec), computes per-point language-aware
    attention weights and differentiates exact metric 3D Spatial Softmax
    coordinates E[xyz] alongside learned geometric tokens.
    """

    def __init__(
        self,
        out_dim: int = 192,
        k_neighbors: int = 8,
        num_tokens: int = 16,
        lang_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.k_neighbors = k_neighbors
        self.num_tokens = num_tokens
        lang_d = lang_dim if lang_dim is not None else out_dim

        # Local EdgeConv block on pure translation-invariant 3D shape: (nbr_xyz - center_xyz) -> 3D
        self.shape_mlp = nn.Sequential(
            nn.Linear(3, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Linear(32, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )

        # Translation-invariant appearance + height + local shape for object grounding:
        # [local_shape(64), z_height(1), rgb(3), chroma_rgb(3)] = 71 dims (NO global X, Y!)
        self.inv_point_mlp = nn.Sequential(
            nn.Linear(64 + 7, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

        # Full scene point MLP (includes xyz_centered for bin/arm spatial context)
        self.fusion_mlp = nn.Sequential(
            nn.Linear(out_dim + 3, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

        # Language-conditioned FiLM modulation on translation-invariant point features
        self.lang_gamma = nn.Linear(lang_d, out_dim)
        self.lang_beta = nn.Linear(lang_d, out_dim)

        # 3D Spatial Softmax attention heads + metric coordinate fusion
        self.token_attn = nn.Linear(out_dim, num_tokens)
        self.target_attn = nn.Sequential(
            nn.Linear(out_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.target_refine = nn.Sequential(
            nn.Linear(out_dim, 64),
            nn.GELU(),
            nn.Linear(64, 3),
        )
        self.target_rot_head = nn.Sequential(
            nn.Linear(out_dim, 64),
            nn.GELU(),
            nn.Linear(64, 6),
        )
        self.token_coord_proj = nn.Sequential(
            nn.Linear(out_dim + 3, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )
        self.global_proj = nn.Sequential(
            nn.Linear(out_dim * 2, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def encode_with_grounding(
        self,
        pcd: torch.Tensor,
        lang_vec: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode (B, N, 6) point cloud and predict grounded 3D target grasp pose.

        target_attn operates strictly on translation-invariant local shape,
        height z, and illumination-normalized chromaticity (never global X, Y)
        so object localization generalizes SE(2)-equivariantly to unseen scenes.
        """
        b, n, _ = pcd.shape
        xyz = pcd[:, :, :3]
        xyz_centered = xyz - torch.tensor([0.30, 0.0, 0.05], device=pcd.device, dtype=pcd.dtype)
        rgb = pcd[:, :, 3:6]
        rgb_sum = rgb.sum(dim=-1, keepdim=True).clamp(min=0.05)
        chroma = rgb / rgb_sum  # Illumination-invariant color ratios

        idx = _knn_indices(xyz_centered, self.k_neighbors)  # (B, N, k)
        batch_idx = torch.arange(b, device=pcd.device)[:, None, None]
        nbr_xyz = xyz_centered[batch_idx, idx]  # (B, N, k, 3)
        center_xyz = xyz_centered.unsqueeze(2).expand_as(nbr_xyz)
        rel_edges = nbr_xyz - center_xyz  # Translation-invariant local surface vectors

        local_shape = self.shape_mlp(rel_edges).max(dim=2).values  # (B, N, 64)
        z_height = xyz[:, :, 2:3]  # Height above table (translation-invariant in XY)
        inv_in = torch.cat([local_shape, z_height, rgb, chroma], dim=-1)  # (B, N, 71)
        inv_feat = self.inv_point_mlp(inv_in)  # (B, N, D)

        if lang_vec is not None:
            gamma = self.lang_gamma(lang_vec).unsqueeze(1)
            beta = self.lang_beta(lang_vec).unsqueeze(1)
            inv_feat_lang = inv_feat * (1.0 + gamma) + beta
        else:
            inv_feat_lang = inv_feat

        # Strictly translation-invariant attention over 3D points -> world-frame E[xyz]
        t_alpha = torch.softmax(self.target_attn(inv_feat_lang).squeeze(-1) * 2.0, dim=1)  # (B, N)
        t_feat = torch.einsum("bn,bnd->bd", t_alpha, inv_feat_lang)  # (B, D)
        t_xyz_base = torch.einsum("bn,bnk->bk", t_alpha, xyz)  # (B, 3)
        target_xyz = t_xyz_base + 0.01 * torch.tanh(self.target_refine(t_feat))
        target_rot6d = self.target_rot_head(t_feat)

        # Scene-level tokens incorporate global XYZ for arm/bin context
        point_feat = self.fusion_mlp(torch.cat([inv_feat_lang, xyz_centered], dim=-1))
        attn_weights = torch.softmax(self.token_attn(point_feat), dim=1)  # (B, N, T)
        slot_feats = torch.einsum("bnt,bnd->btd", attn_weights, point_feat)  # (B, T, D)
        slot_xyz = torch.einsum("bnt,bnk->btk", attn_weights, xyz_centered)  # (B, T, 3)
        tokens = self.token_coord_proj(torch.cat([slot_feats, slot_xyz], dim=-1))

        max_pool = point_feat.max(dim=1).values
        mean_pool = point_feat.mean(dim=1)
        global_feat = self.global_proj(torch.cat([max_pool, mean_pool], dim=-1))
        return tokens, global_feat, target_xyz, target_rot6d

    def forward(
        self,
        pcd: torch.Tensor,
        lang_vec: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode (B, N, 6) point cloud -> (tokens, global_feat)."""
        tokens, global_feat, _, _ = self.encode_with_grounding(pcd, lang_vec=lang_vec)
        return tokens, global_feat
