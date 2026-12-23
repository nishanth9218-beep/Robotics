import torch

from omnivox.config import VoxelGridSpec
from omnivox.data.camera_rig import build_surround_ego2feat
from omnivox.ops.voxel_projection import (
    fused_voxel_project,
    fused_voxel_project_reference,
    naive_pytorch_voxel_project,
)


def test_fused_matches_naive_grid_sample():
    torch.manual_seed(0)
    grid = VoxelGridSpec(nx=20, ny=20, nz=4)
    feats = torch.randn(2, 6, 8, 16, 44, dtype=torch.float32, requires_grad=True)
    ego2feat = build_surround_ego2feat(128, 352, stride=8).unsqueeze(0).expand(2, -1, -1, -1)

    out_fused = fused_voxel_project(feats, ego2feat, grid)
    out_naive = naive_pytorch_voxel_project(feats, ego2feat, grid)

    assert out_fused.shape == (2, 8, 4, 20, 20)
    assert torch.allclose(out_fused, out_naive, atol=1e-5, rtol=1e-4)


def test_voxel_projection_backward_finite_diff():
    torch.manual_seed(1)
    grid = VoxelGridSpec(x_range=(2.0, 10.0), y_range=(-4.0, 4.0), z_range=(0.0, 2.0), nx=4, ny=4, nz=2)
    feats = torch.randn(1, 2, 3, 8, 12, dtype=torch.float64, requires_grad=True)
    ego2feat = build_surround_ego2feat(64, 96, stride=8)[:2].unsqueeze(0)

    def fn(x):
        return fused_voxel_project_reference(x, ego2feat, grid)

    assert torch.autograd.gradcheck(fn, (feats,), eps=1e-5, atol=1e-4)


def test_behind_camera_voxels_are_zeroed_without_nans():
    grid = VoxelGridSpec(x_range=(-20.0, -5.0), y_range=(-2.0, 2.0), z_range=(0.0, 2.0), nx=4, ny=4, nz=2)
    # Use only front camera (voxels behind at x < -5 are behind CAM_FRONT)
    feats = torch.ones(1, 1, 4, 16, 44)
    ego2feat = build_surround_ego2feat(128, 352, stride=8)[:1].unsqueeze(0)
    out = fused_voxel_project(feats, ego2feat, grid)
    assert torch.isfinite(out).all()
    assert torch.all(out == 0.0)
