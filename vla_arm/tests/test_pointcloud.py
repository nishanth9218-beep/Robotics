"""Unit tests for RGB-D point-cloud unprojection, FPS, and PointCloudEncoder."""

import mujoco
import numpy as np
import torch

from vla_arm.pointcloud import (
    PointCloudEncoder,
    camera_extrinsics_opencv,
    camera_intrinsics,
    farthest_point_sample,
    rgbd_to_pointcloud,
)
from vla_arm.scene_builder import build_scene_spec


def test_camera_intrinsics_and_unprojection_roundtrip():
    spec, _ = build_scene_spec(seed=1, num_items=1, camera_res=(120, 160))
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    K = camera_intrinsics(model, "overhead_cam", width=160, height=120)
    T = camera_extrinsics_opencv(model, data, "overhead_cam")

    # Overhead camera sits at z=0.92 looking straight down (-Z_world)
    assert np.isclose(T[2, 3], 0.92, atol=1e-4)
    # Depth = 0.88 m corresponds to z_world = 0.92 - 0.88 = 0.04 m (inside workspace box)
    rgb = np.full((120, 160, 3), 200, dtype=np.uint8)
    depth = np.full((120, 160), 0.88, dtype=np.float32)

    pcd = rgbd_to_pointcloud(rgb, depth, K, T)
    assert len(pcd) > 100
    assert np.allclose(pcd[:, 2], 0.04, atol=1e-3)
    assert np.allclose(pcd[:, 3:6], 200.0 / 255.0, atol=1e-3)


def test_farthest_point_sample_exact_count():
    rng = np.random.default_rng(0)
    pts = rng.uniform(0.0, 1.0, size=(300, 6)).astype(np.float32)
    sampled = farthest_point_sample(pts, num_points=128, rng=rng)
    assert sampled.shape == (128, 6)

    small = pts[:30]
    padded = farthest_point_sample(small, num_points=64, rng=rng)
    assert padded.shape == (64, 6)


def test_pointcloud_encoder_forward_shapes():
    enc = PointCloudEncoder(out_dim=128, k_neighbors=8, num_tokens=10)
    x = torch.randn(4, 64, 6)
    tokens, global_feat = enc(x)
    assert tokens.shape == (4, 10, 128)
    assert global_feat.shape == (4, 128)
