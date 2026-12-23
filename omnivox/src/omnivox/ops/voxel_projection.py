from __future__ import annotations

import torch
import torch.nn.functional as F

from omnivox.config import VoxelGridSpec

try:
    import omnivox_cuda as _C  # type: ignore[import-not-found]
except ImportError:
    _C = None


def has_cuda_extension() -> bool:
    """Returns True if the compiled custom CUDA C++ kernel is available."""
    return _C is not None


def fused_voxel_project_reference(
    feats: torch.Tensor,
    ego2feat: torch.Tensor,
    grid: VoxelGridSpec,
) -> torch.Tensor:
    """
    Exact differentiable PyTorch reference matching the custom CUDA kernel semantics.

    Args:
        feats: (B, N_cam, C, H, W) multi-camera feature maps.
        ego2feat: (B, N_cam, 4, 4) projection matrices from ego 3D metric coords (x, y, z, 1)
            to feature pixel homogeneous coords (u * d, v * d, d, 1).
        grid: VoxelGridSpec defining the 3D volume geometry.

    Returns:
        (B, C, Z, Y, X) aggregated 3D voxel features averaged across valid cameras.
    """
    B, N_cam, C, H, W = feats.shape
    device = feats.device
    dtype = feats.dtype

    # (Z, Y, X, 3) -> (1, 1, N_vox, 4)
    centers = grid.voxel_centers(device=device, dtype=torch.float32)
    N_vox = grid.nz * grid.ny * grid.nx
    pts = centers.reshape(1, 1, N_vox, 3)
    ones = torch.ones((1, 1, N_vox, 1), device=device, dtype=torch.float32)
    pts_h = torch.cat([pts, ones], dim=-1)  # (1, 1, N_vox, 4)

    # Project: (B, N_cam, 3, 4) @ (1, 1, 4, N_vox) -> (B, N_cam, 3, N_vox)
    proj = ego2feat.to(torch.float32)[..., :3, :]
    uvd = torch.matmul(proj, pts_h.transpose(-1, -2))  # (B, N_cam, 3, N_vox)

    u_h = uvd[:, :, 0, :]
    v_h = uvd[:, :, 1, :]
    d = uvd[:, :, 2, :]

    safe_d = torch.where(d > grid.min_depth, d, torch.ones_like(d))
    u = u_h / safe_d
    v = v_h / safe_d

    valid = (
        (d > grid.min_depth)
        & (u >= 0.0)
        & (u <= float(W - 1))
        & (v >= 0.0)
        & (v <= float(H - 1))
    )

    # Clamp coordinates for safe indexing; invalid voxels are zeroed by `valid` mask
    u_clamped = torch.where(valid, u, torch.zeros_like(u))
    v_clamped = torch.where(valid, v, torch.zeros_like(v))

    u0 = torch.floor(u_clamped).to(torch.long)
    v0 = torch.floor(v_clamped).to(torch.long)
    u1 = torch.clamp(u0 + 1, max=W - 1)
    v1 = torch.clamp(v0 + 1, max=H - 1)

    du = (u_clamped - u0.to(torch.float32)).to(dtype)
    dv = (v_clamped - v0.to(torch.float32)).to(dtype)

    w00 = (1.0 - du) * (1.0 - dv)
    w01 = du * (1.0 - dv)
    w10 = (1.0 - du) * dv
    w11 = du * dv

    # Flatten feats spatial dims: (B * N_cam, C, H * W)
    feats_flat = feats.reshape(B * N_cam, C, H * W)
    idx00 = (v0 * W + u0).reshape(B * N_cam, 1, N_vox).expand(-1, C, -1)
    idx01 = (v0 * W + u1).reshape(B * N_cam, 1, N_vox).expand(-1, C, -1)
    idx10 = (v1 * W + u0).reshape(B * N_cam, 1, N_vox).expand(-1, C, -1)
    idx11 = (v1 * W + u1).reshape(B * N_cam, 1, N_vox).expand(-1, C, -1)

    f00 = torch.gather(feats_flat, 2, idx00)
    f01 = torch.gather(feats_flat, 2, idx01)
    f10 = torch.gather(feats_flat, 2, idx10)
    f11 = torch.gather(feats_flat, 2, idx11)

    sampled = (
        f00 * w00.reshape(B * N_cam, 1, N_vox)
        + f01 * w01.reshape(B * N_cam, 1, N_vox)
        + f10 * w10.reshape(B * N_cam, 1, N_vox)
        + f11 * w11.reshape(B * N_cam, 1, N_vox)
    )
    valid_mask = valid.reshape(B * N_cam, 1, N_vox).to(dtype)
    sampled = (sampled * valid_mask).reshape(B, N_cam, C, N_vox)

    valid_cnt = valid.sum(dim=1, keepdim=True).to(dtype).clamp(min=1.0)  # (B, 1, N_vox)
    out = sampled.sum(dim=1) / valid_cnt  # (B, C, N_vox)
    return out.reshape(B, C, grid.nz, grid.ny, grid.nx)


def naive_pytorch_voxel_project(
    feats: torch.Tensor,
    ego2feat: torch.Tensor,
    grid: VoxelGridSpec,
) -> torch.Tensor:
    """
    Un-fused baseline using standard PyTorch F.grid_sample and 5D intermediate coordinate grids.
    Used for latency and memory benchmarking against the fused kernel.
    """
    B, N_cam, C, H, W = feats.shape
    device = feats.device
    dtype = feats.dtype

    centers = grid.voxel_centers(device=device, dtype=torch.float32)
    N_vox = grid.nz * grid.ny * grid.nx
    pts = centers.reshape(1, 1, N_vox, 3)
    pts_h = torch.cat([pts, torch.ones((1, 1, N_vox, 1), device=device)], dim=-1)

    uvd = torch.matmul(ego2feat.to(torch.float32)[..., :3, :], pts_h.transpose(-1, -2))
    d = uvd[:, :, 2, :]
    safe_d = torch.where(d > grid.min_depth, d, torch.ones_like(d))
    u = uvd[:, :, 0, :] / safe_d
    v = uvd[:, :, 1, :] / safe_d

    valid = (d > grid.min_depth) & (u >= 0.0) & (u <= W - 1) & (v >= 0.0) & (v <= H - 1)
    gx = 2.0 * u / max(W - 1, 1) - 1.0
    gy = 2.0 * v / max(H - 1, 1) - 1.0
    sample_grid = torch.stack([gx, gy], dim=-1).reshape(B * N_cam, grid.nz, grid.ny * grid.nx, 2)

    sampled = F.grid_sample(
        feats.reshape(B * N_cam, C, H, W),
        sample_grid.to(dtype),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    sampled = sampled.reshape(B, N_cam, C, N_vox) * valid.reshape(B, N_cam, 1, N_vox).to(dtype)
    valid_cnt = valid.sum(dim=1, keepdim=True).to(dtype).clamp(min=1.0)
    return (sampled.sum(dim=1) / valid_cnt).reshape(B, C, grid.nz, grid.ny, grid.nx)


class _FusedVoxelProjectFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        feats: torch.Tensor,
        ego2feat: torch.Tensor,
        nx: int,
        ny: int,
        nz: int,
        x_min: float,
        y_min: float,
        z_min: float,
        dx: float,
        dy: float,
        dz: float,
        min_depth: float,
    ) -> torch.Tensor:
        ctx.save_for_backward(ego2feat)
        ctx.meta = (
            feats.size(1),
            feats.size(3),
            feats.size(4),
            x_min,
            y_min,
            z_min,
            dx,
            dy,
            dz,
            min_depth,
        )
        return _C.fused_voxel_bilinear_sample_forward(
            feats,
            ego2feat,
            nx,
            ny,
            nz,
            x_min,
            y_min,
            z_min,
            dx,
            dy,
            dz,
            min_depth,
        )

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (ego2feat,) = ctx.saved_tensors
        n_cam, h, w, x_min, y_min, z_min, dx, dy, dz, min_depth = ctx.meta
        grad_feats = _C.fused_voxel_bilinear_sample_backward(
            grad_out,
            ego2feat,
            n_cam,
            h,
            w,
            x_min,
            y_min,
            z_min,
            dx,
            dy,
            dz,
            min_depth,
        )
        return grad_feats, None, None, None, None, None, None, None, None, None, None, None


def fused_voxel_project(
    feats: torch.Tensor,
    ego2feat: torch.Tensor,
    grid: VoxelGridSpec,
    use_cuda_kernel: bool = True,
) -> torch.Tensor:
    """
    Projects 6-camera 2D features into a 3D ego-centric voxel volume via bilinear sampling.

    Automatically dispatches to the custom fused CUDA C++ kernel on CUDA devices when compiled,
    and falls back to the exact differentiable PyTorch reference on CPU / MPS / ONNX export.
    """
    if (
        use_cuda_kernel
        and _C is not None
        and feats.is_cuda
        and ego2feat.is_cuda
        and not torch.onnx.is_in_onnx_export()
    ):
        return _FusedVoxelProjectFn.apply(
            feats,
            ego2feat,
            grid.nx,
            grid.ny,
            grid.nz,
            grid.x_min,
            grid.y_min,
            grid.z_min,
            grid.dx,
            grid.dy,
            grid.dz,
            grid.min_depth,
        )
    return fused_voxel_project_reference(feats, ego2feat, grid)
