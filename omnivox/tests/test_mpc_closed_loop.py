from pathlib import Path

import torch

from omnivox.config import OmniVoxConfig, VoxelGridSpec
from omnivox.data.taxonomy import CLASS_TO_ID
from omnivox.deploy.export_onnx_trt import export_to_onnx
from omnivox.models.omnivox_net import OmniVoxNet
from omnivox.planning.mpc_controller import KinematicBicycleMPC, MPCConfig
from omnivox.planning.occupancy_costmap import OccupancyESDF


def test_mpc_avoids_sudden_cutin_obstacle_in_esdf():
    grid = VoxelGridSpec(nx=50, ny=50, nz=4)
    occ_logits = torch.full((18, 4, 50, 50), -5.0)
    occ_logits[0] = 5.0  # free space prior

    # Place an auto-rickshaw directly ahead at x=9.5m, y=0.0m cutting inward
    ix = int((9.5 - grid.x_min) / grid.dx)
    iy = int((0.0 - grid.y_min) / grid.dy)
    occ_logits[0, 1:3, iy - 1 : iy + 2, ix - 1 : ix + 2] = -5.0
    occ_logits[CLASS_TO_ID["auto_rickshaw"], 1:3, iy - 1 : iy + 2, ix - 1 : ix + 2] = 6.0

    bev_flow = torch.zeros((2, 50, 50))
    bev_flow[0, iy - 1 : iy + 2, ix - 1 : ix + 2] = 2.0

    esdf = OccupancyESDF.from_model_output(occ_logits, bev_flow, grid)
    mpc = KinematicBicycleMPC(MPCConfig(target_speed_m_s=12.0))
    cmd = mpc.solve(ego_speed=11.0, prev_steer=0.0, esdf=esdf)

    # MPC must either decelerate strongly or steer away cleanly
    assert cmd.accel < 0.0 or abs(cmd.steer) > 0.05
    assert -mpc.cfg.max_steer_rad <= cmd.steer <= mpc.cfg.max_steer_rad
    assert mpc.cfg.min_accel_m_s2 <= cmd.accel <= mpc.cfg.max_accel_m_s2


def test_onnx_export_validates_cleanly(tmp_path: Path):
    cfg = OmniVoxConfig(
        image_height=64,
        image_width=176,
        voxel_grid=VoxelGridSpec(nx=16, ny=16, nz=4),
        base_channels=8,
        feat_channels=16,
        voxel_hidden_channels=16,
        traj_embed_dim=16,
    )
    model = OmniVoxNet(cfg)
    onnx_file = export_to_onnx(model, cfg, tmp_path / "omnivox_test.onnx")
    assert onnx_file.exists()
    assert onnx_file.stat().st_size > 1024
